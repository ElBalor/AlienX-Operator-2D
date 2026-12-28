"""FastAPI backend for The Oracle multimodal demo.

Wraps OracleMultimodal (image + video + audio) and exposes:
  GET  /api/health
  POST /api/predict          (image)
  POST /api/predict/audio    (audio)
  POST /api/predict/video    (video)
  POST /api/verify-link      (paste a URL)
"""
from __future__ import annotations

import io
import os
import sys
import tempfile
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None
try:
    import torch
except ImportError:
    torch = None

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ORACLE_AVAILABLE = False
try:
    from oracle import OracleMultimodal, build_model, load_checkpoint
    from oracle.audio_features import audio_evidence
    from oracle.dataset import decode_clip, decode_clip_audio_only
    from oracle.features import forensic_features, jpeg_error_level
    ORACLE_AVAILABLE = True
except Exception:
    OracleMultimodal = None
    build_model = None
    load_checkpoint = None
    audio_evidence = None
    decode_clip = None
    decode_clip_audio_only = None
    forensic_features = None
    jpeg_error_level = None

MANIPULATION_TYPES = ["real", "deepfake", "face2face", "faceswap", "neuraltextures"]

APP_DIR = Path(__file__).resolve().parent
WEB_DIR = APP_DIR.parent / "web" / "public"
DEFAULT_CKPT = PROJECT_ROOT / "data" / "runs" / "oracle" / "best.pt"
CHECKPOINT = Path(os.environ.get("ORACLE_CHECKPOINT", str(DEFAULT_CKPT))).expanduser()
IMAGE_SIZE = 224
FRAMES = 8
DEVICE = None
if torch is not None:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = None
model_config = None
checkpoint_epoch = None
load_error = None


def _load() -> None:
    global model, model_config, checkpoint_epoch, load_error, MANIPULATION_TYPES
    if model is not None or load_error is not None:
        return
    if not CHECKPOINT.is_file():
        load_error = f"Checkpoint not found: {CHECKPOINT}"
        return
    try:
        m, payload = load_checkpoint(CHECKPOINT, map_location="cpu")
        m.to(DEVICE).eval()
        model = m
        model_config = payload.get("model_config") or payload.get("config") or {}
        checkpoint_epoch = payload.get("epoch")
        types = (payload.get("manipulation_types")
                 or (payload.get("preset") and None)
                 or getattr(m, "manipulation_types", None))
        if types:
            MANIPULATION_TYPES = list(types)
        load_error = None
    except Exception as exc:  # noqa: BLE001
        model = None
        load_error = f"{type(exc).__name__}: {exc}"


def _manip_probs(logits: torch.Tensor) -> list[float]:
    t = logits.float()
    if t.ndim == 1:
        t = t.unsqueeze(0)
    probs = torch.softmax(t, dim=-1)[0].detach().cpu().tolist()
    return [float(p) for p in probs]


def _top_type(probs: list[float]) -> str:
    idx = int(np.argmax(probs))
    return MANIPULATION_TYPES[idx] if idx < len(MANIPULATION_TYPES) else str(idx)


def _explain_result(predicted: str, confidence: float, head_preds: dict,
                    audio_present: bool, spike: tuple | None = None) -> str:
    parts = [f"This is a {predicted} (confidence {confidence:.2f})."]
    agreeing = [h for h, p in head_preds.items() if p == predicted]
    if len(agreeing) == len(head_preds):
        parts.append("Image, video" + (" and audio" if audio_present else "")
                    + " heads agree.")
    else:
        disagreeing = [h for h, p in head_preds.items() if p != predicted]
        parts.append("Heads disagree (" + ", ".join(disagreeing) + "); fused decision used.")
    if spike is not None:
        vr, ar = spike
        if vr >= 0.5 or ar >= 0.5:
            parts.append(f"Physics-violation spikes are high (video {vr:.2f}, "
                         f"audio {ar:.2f}), indicating manipulated motion/speech.")
        else:
            parts.append(f"Physics-violation spikes are low (video {vr:.2f}, "
                         f"audio {ar:.2f}).")
    if not audio_present:
        parts.append("No audio track was present, so the audio head was absent.")
    parts.append("VERDICT: " + ("AUTHENTIC" if predicted == "real" else "MANIPULATED") + ".")
    return " ".join(parts)


def _image_features(raw: bytes) -> torch.Tensor:
    with Image.open(io.BytesIO(raw)) as opened:
        opened.verify()
    with Image.open(io.BytesIO(raw)) as opened:
        image = opened.convert("RGB")
    ela_source = jpeg_error_level(image)
    ela_pixels = (ela_source.squeeze(0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
    ela_image = Image.fromarray(ela_pixels, mode="L")
    rgb_image = ImageOps.fit(image, (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.BICUBIC)
    view_ela = ImageOps.fit(ela_image, (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.BICUBIC)
    rgb = torch.from_numpy(np.asarray(rgb_image, dtype=np.float32).copy()).permute(2, 0, 1).unsqueeze(0).div_(255.0)
    ela = torch.from_numpy(np.asarray(view_ela, dtype=np.float32).copy()).unsqueeze(0).unsqueeze(0).div_(255.0)
    forensic = forensic_features(rgb, ela)
    return torch.cat([rgb, forensic], dim=1)  # [1,9,H,W]


def _run_image(raw: bytes) -> dict:
    _load()
    if model is None:
        raise HTTPException(503, load_error or "Model not loaded")
    features = _image_features(raw)  # [1,9,H,W]
    # image branch expects [B,T,3,H,W] and [B,T,6,H,W]
    rgb = features[:, :3].unsqueeze(1)  # [1,1,3,H,W]
    forensic = features[:, 3:].unsqueeze(1)  # [1,1,6,H,W]
    with torch.inference_mode():
        out = model(rgb.to(DEVICE), forensic.to(DEVICE),
                    torch.zeros(1, 5, 16, 1, device=DEVICE),
                    video_mask=torch.tensor([True], device=DEVICE),
                    audio_mask=torch.tensor([False], device=DEVICE))
    image_logits = out["image"][0]
    probs = _manip_probs(image_logits)
    top = _top_type(probs)
    is_fake = top != "real"
    fused_logits = out.get("fused")
    fused_probs = _manip_probs(fused_logits) if fused_logits is not None else probs
    fused_top = _top_type(fused_probs)
    idx = MANIPULATION_TYPES.index(top) if top in MANIPULATION_TYPES else 0
    explanation = _explain_result(top, float(probs[idx]), {"image": top}, False)
    return {
        "modality": "image",
        "manipulation_type": top,
        "predicted_type": top,
        "manipulation_probabilities": probs,
        "class_probabilities": probs,
        "fake_score": float(1.0 - probs[0]),
        "fake_score_percent": round((1.0 - probs[0]) * 100, 2),
        "threshold": 0.5,
        "threshold_percent": 50.0,
        "device": str(DEVICE),
        "notice": "Image scored by the image head (T=1).",
        "explanation": explanation,
    }


def _run_audio(raw: bytes, suffix: str) -> dict:
    _load()
    if model is None:
        raise HTTPException(503, load_error or "Model not loaded")
    handle = tempfile.NamedTemporaryFile(delete=False, suffix=suffix or ".bin")
    try:
        handle.write(raw); handle.close()
        clip = decode_clip_audio_only(handle.name)
    finally:
        try: os.unlink(handle.name)
        except OSError: pass
    has_audio = bool(clip["has_audio"])
    if not has_audio:
        raise HTTPException(400, "No decodable audio stream found.")
    audio = clip["audio"].unsqueeze(0).to(DEVICE)  # [1,5,64,T]
    frames = int(model.frames)
    size = IMAGE_SIZE
    rgb = torch.zeros(1, frames, 3, size, size, device=DEVICE)
    forensic = torch.zeros(1, frames, 6, size, size, device=DEVICE)
    with torch.inference_mode():
        out = model(rgb, forensic, audio,
                    video_mask=torch.tensor([False], device=DEVICE),
                    audio_mask=torch.tensor([True], device=DEVICE))
    audio_logits = out["audio"][0]
    probs = _manip_probs(audio_logits)
    top = _top_type(probs)
    idx = MANIPULATION_TYPES.index(top) if top in MANIPULATION_TYPES else 0
    explanation = _explain_result(top, float(probs[idx]), {"audio": top}, True)
    return {
        "modality": "audio",
        "manipulation_type": top,
        "predicted_type": top,
        "manipulation_probabilities": probs,
        "class_probabilities": probs,
        "fake_score": float(1.0 - probs[0]),
        "fake_score_percent": round((1.0 - probs[0]) * 100, 2),
        "threshold": 0.5,
        "threshold_percent": 50.0,
        "device": str(DEVICE),
        "notice": "Audio scored by the audio head alone.",
        "explanation": explanation,
    }


def _run_video(raw: bytes, suffix: str) -> dict:
    _load()
    if model is None:
        raise HTTPException(503, load_error or "Model not loaded")
    handle = tempfile.NamedTemporaryFile(delete=False, suffix=suffix or ".bin")
    try:
        handle.write(raw); handle.close()
        rgb, waveform = decode_clip(handle.name, frames=FRAMES, size=IMAGE_SIZE)
    finally:
        try: os.unlink(handle.name)
        except OSError: pass
    has_audio = waveform is not None
    blank = torch.zeros(1, 1, IMAGE_SIZE, IMAGE_SIZE)
    forensic = torch.cat([forensic_features(rgb[i:i+1], blank) for i in range(rgb.shape[0])], dim=0)
    audio = (audio_evidence(waveform, 16000)[0] if has_audio
             else torch.zeros(5, 64, 1))
    rgb_b = rgb.unsqueeze(0).to(DEVICE)
    forensic_b = forensic.unsqueeze(0).to(DEVICE)
    audio_b = audio.unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        out = model(rgb_b, forensic_b, audio_b,
                    video_mask=torch.tensor([True], device=DEVICE),
                    audio_mask=torch.tensor([has_audio], device=DEVICE))
    fused_logits = out["fused"][0]
    video_logits = out["video"][0]
    audio_logits = out["audio"][0]
    image_logits = out.get("image")
    image_probs = _manip_probs(image_logits[0]) if image_logits is not None else None
    fused_probs = _manip_probs(fused_logits)
    video_probs = _manip_probs(video_logits)
    audio_probs = _manip_probs(audio_logits) if has_audio else None
    top = _top_type(fused_probs)
    video_top = _top_type(video_probs)
    head_preds = {"video": video_top}
    if image_probs is not None:
        head_preds["image"] = _top_type(image_probs)
    if audio_probs is not None:
        head_preds["audio"] = _top_type(audio_probs)
    idx = MANIPULATION_TYPES.index(top) if top in MANIPULATION_TYPES else 0
    explanation = _explain_result(top, float(fused_probs[idx]), head_preds, has_audio)
    result = {
        "modality": "audiovisual" if has_audio else "video",
        "manipulation_type": top,
        "predicted_type": top,
        "manipulation_probabilities": fused_probs,
        "class_probabilities": fused_probs,
        "fake_score": float(1.0 - fused_probs[0]),
        "fake_score_percent": round((1.0 - fused_probs[0]) * 100, 2),
        "fused_fake_score_percent": round((1.0 - fused_probs[0]) * 100, 2),
        "threshold": 0.5,
        "threshold_percent": 50.0,
        "has_audio": has_audio,
        "device": str(DEVICE),
        "notice": "Fused decision over video + audio.",
        "explanation": explanation,
    }
    result["video"] = {"fake_score_percent": round((1.0 - video_probs[0]) * 100, 2),
                       "manipulation_probabilities": video_probs}
    if image_probs is not None:
        result["image"] = {"fake_score_percent": round((1.0 - image_probs[0]) * 100, 2),
                           "manipulation_probabilities": image_probs}
    if audio_probs is not None:
        result["audio"] = {"fake_score_percent": round((1.0 - audio_probs[0]) * 100, 2),
                           "manipulation_probabilities": audio_probs}
    return result


AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac", ".wma", ".webm"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mpg", ".mpeg"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

app = FastAPI(title="The Oracle Multimodal Demo", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


@app.on_event("startup")
def _startup() -> None:
    _load()


@app.get("/api/health")
def health() -> dict:
    return {"status": "ready" if model is not None else "unavailable",
            "device": str(DEVICE), "checkpoint_epoch": checkpoint_epoch, "error": load_error}


@app.post("/api/predict")
async def predict(image: UploadFile = File(...)) -> dict:
    raw = await image.read()
    if not raw:
        raise HTTPException(400, "empty file")
    return _run_image(raw)


@app.post("/api/predict/audio")
async def predict_audio(file: UploadFile = File(...)) -> dict:
    raw = await file.read()
    suffix = Path(file.filename or "").suffix.lower()
    return _run_audio(raw, suffix)


@app.post("/api/predict/video")
async def predict_video(file: UploadFile = File(...)) -> dict:
    raw = await file.read()
    suffix = Path(file.filename or "").suffix.lower()
    return _run_video(raw, suffix)


# In-memory cache of resolved media so a later "download" request doesn't
# re-fetch / re-extract the same URL.
_MEDIA_CACHE: dict[str, dict] = {}


def _resolve_media(url: str) -> tuple[bytes, str, str, str]:
    """Resolve a URL to (raw_bytes, suffix, title, download_url).

    Tries a direct fetch first (works for direct media links). Falls back to
    yt-dlp for pages / social-media links (YouTube, etc.), which downloads
    the best available media to a temp file and returns its bytes plus the
    original media URL for a "download" button.
    """
    import urllib.request
    suffix = ""
    lower = url.lower().split("?")[0]
    for s in IMAGE_SUFFIXES | AUDIO_SUFFIXES | VIDEO_SUFFIXES:
        if lower.endswith(s):
            suffix = s
            break
    # 1) direct fetch
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "TheOracle/2.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
            ctype = resp.headers.get("Content-Type", "").lower()
        if "text/html" not in ctype and "text/plain" not in ctype:
            if not suffix:
                if "image" in ctype:
                    suffix = ".jpg"
                elif "audio" in ctype:
                    suffix = ".wav"
                elif "video" in ctype:
                    suffix = ".mp4"
            return raw, suffix, url.rsplit("/", 1)[-1] or "media", url
    except Exception:  # noqa: BLE001
        pass

    # 2) yt-dlp fallback (YouTube, social, etc.)
    try:
        import yt_dlp
    except ImportError as exc:
        raise HTTPException(400, f"yt-dlp unavailable: {exc}")
    tmpdir = tempfile.mkdtemp(prefix="oracle_dl_")
    outtmpl = os.path.join(tmpdir, "%(id)s.%(ext)s")
    ydl_opts = {
        "outtmpl": outtmpl,
        "format": "best[ext=mp4]/best",
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "socket_timeout": 30,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            if info is None:
                raise HTTPException(400, "Could not extract media from URL.")
            title = info.get("title") or info.get("id") or "media"
            # find downloaded file
            downloaded = None
            for name in os.listdir(tmpdir):
                if os.path.isfile(os.path.join(tmpdir, name)):
                    downloaded = os.path.join(tmpdir, name)
                    break
            if downloaded is None:
                # maybe yt-dlp returned a direct url without downloading
                direct = info.get("url")
                if direct:
                    return _resolve_direct(direct, title)
                raise HTTPException(400, "No media file downloaded.")
            with open(downloaded, "rb") as fh:
                raw = fh.read()
            suf = Path(downloaded).suffix.lower() or ".mp4"
            media_url = info.get("url") or url
            return raw, suf, title, media_url
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"Could not resolve URL via yt-dlp: {exc}")


def _resolve_direct(url: str, title: str) -> tuple[bytes, str, str, str]:
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "TheOracle/2.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read()
        ctype = resp.headers.get("Content-Type", "").lower()
    suffix = ".mp4"
    if "image" in ctype:
        suffix = ".jpg"
    elif "audio" in ctype:
        suffix = ".wav"
    return raw, suffix, title, url


@app.post("/api/verify-link")
async def verify_link(payload: dict) -> dict:
    url = (payload or {}).get("url", "").strip()
    if not url:
        raise HTTPException(400, "url required")
    try:
        raw, suffix, title, media_url = _resolve_media(url)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"Could not resolve URL: {exc}")
    # cache for later download
    _MEDIA_CACHE[url] = {"raw": raw, "suffix": suffix, "title": title, "media_url": media_url}
    if "image" in (suffix + "").lower() or suffix in IMAGE_SUFFIXES:
        result = _run_image(raw)
    elif suffix in AUDIO_SUFFIXES:
        result = _run_audio(raw, suffix or ".wav")
    elif suffix in VIDEO_SUFFIXES:
        result = _run_video(raw, suffix or ".mp4")
    else:
        try:
            result = _run_image(raw)
        except Exception:
            raise HTTPException(400, "Could not determine media type from URL.")
    result["source_title"] = title
    import urllib.parse as _up
    result["download_url"] = f"/api/download?url={_up.quote(url, safe='')}"
    result["downloadable"] = True
    return result


@app.get("/api/download")
def download_media(url: str) -> "StreamingResponse":
    from fastapi.responses import StreamingResponse
    import urllib.parse as _up
    url = _up.unquote(url)
    cached = _MEDIA_CACHE.get(url)
    if cached is not None:
        raw = cached["raw"]
        suffix = cached["suffix"]
        title = cached["title"]
    else:
        try:
            raw, suffix, title, _ = _resolve_media(url)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(400, f"Could not resolve URL: {exc}")
    safe_title = "".join(c if c.isalnum() or c in "._-" else "_" for c in (title or "media"))
    filename = f"{safe_title}{suffix or ''}"
    def _gen():
        chunk = 64 * 1024
        for i in range(0, len(raw), chunk):
            yield raw[i:i + chunk]
    return StreamingResponse(_gen(), media_type="application/octet-stream",
                            headers={"Content-Disposition": f'attachment; filename="{filename}"'})


if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
else:
    @app.get("/")
    def root() -> dict:
        return {"status": "ok", "note": "web dir not found"}
