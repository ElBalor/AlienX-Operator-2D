"""Privacy-conscious inference API for The Oracle image checkpoint."""

from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

from oracle import OracleHybridDetector
from oracle.domain_head import DOMAIN_KINDS, DOMAIN_KEYS, DOMAIN_LABELS, build_domain_head
from oracle.features import forensic_features, jpeg_error_level

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
REPO_ROOT = APP_DIR.parents[1]
DEFAULT_CHECKPOINT = APP_DIR / "best.pt"
if not DEFAULT_CHECKPOINT.is_file():
    DEFAULT_CHECKPOINT = REPO_ROOT / "oracle-run-hybrid-pilot" / "best.pt"
CHECKPOINT = Path(os.environ.get("ORACLE_CHECKPOINT", str(DEFAULT_CHECKPOINT))).expanduser()
MAX_UPLOAD_BYTES = int(os.environ.get("ORACLE_MAX_UPLOAD_BYTES", 4 * 1024 * 1024))
MAX_BATCH_IMAGES = int(os.environ.get("ORACLE_MAX_BATCH_IMAGES", 8))
MAX_BATCH_BYTES = int(os.environ.get("ORACLE_MAX_BATCH_BYTES", 4 * 1024 * 1024))
MAX_IMAGE_PIXELS = int(os.environ.get("ORACLE_MAX_IMAGE_PIXELS", 20_000_000))
FAIL_CLOSED = os.environ.get("ORACLE_FAIL_CLOSED", "1").strip().lower() not in {"0", "false", "no", "off"}
DOMAIN_VIEW_SPREAD = float(os.environ.get("ORACLE_DOMAIN_VIEW_SPREAD", "0.20"))
IMAGE_SIZE = 224
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

torch.set_num_threads(max(1, min(4, int(os.environ.get("ORACLE_TORCH_THREADS", "2")))))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model: OracleHybridDetector | None = None
validation_threshold: float | None = None
checkpoint_epoch: int | None = None
load_error: str | None = None
domain_rows: list[dict] = []
domain_split: str | None = None
domain_head = None
domain_labels: list[str] = []
domain_metrics: dict | None = None

# The checkpoint has a single real/fake head. These are the training domains it
# was fitted and evaluated on; they are reported as measured reliability, never
# as a per-image generator identification.
DOMAINS = (
    ("ffpp", "Deepfake faces (FF++)", "fake"),
    ("synthetic_portrait", "AI-generated portraits", "fake"),
    ("synthetic_art", "AI-generated artwork", "fake"),
    ("edited_photoshop", "Photoshop-style edits", "fake"),
    ("real_photo", "Real photographs", "real"),
    ("real_art", "Real artwork and paintings", "real"),
)

app = FastAPI(title="The Oracle Image Scoring API", version="1.1.0")
origins = [v.strip() for v in os.environ.get("ORACLE_ALLOWED_ORIGINS", "*").split(",") if v.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


def _load_domain_rows(payload: dict) -> None:
    """Read the per-domain numbers the checkpoint measured for itself."""
    global domain_rows, domain_split
    domain_rows, domain_split = [], None
    for split in ("test", "validation"):
        metrics = payload.get(f"{split}_metrics_calibrated") or {}
        buckets = metrics.get("buckets") or {}
        if not buckets:
            continue
        rows = []
        for key, label, kind in DOMAINS:
            entry = buckets.get(key) or {}
            if kind == "fake":
                rate = entry.get("true_positive_rate_fake", entry.get("recall_fake"))
                rate_label = "detection rate" if rate is not None else "not evaluated"
            else:
                rate = entry.get("false_positive_rate_real")
                rate_label = "false-alarm rate" if rate is not None else "not evaluated"
            rows.append({"key": key, "label": label, "kind": kind, "n": entry.get("n"),
                         "mean_fake_probability": entry.get(
                             "mean_fake_probability_on_fake" if kind == "fake" else "mean_fake_probability_on_real"),
                         "rate": rate, "rate_label": rate_label,
                         "evaluated": bool(entry)})
        domain_rows, domain_split = rows, split
        return


def _load_domain_head(payload: dict) -> None:
    """Attach the optional six-domain head that train_domain_head.py merges in."""
    global domain_head, domain_labels, domain_metrics
    domain_head, domain_labels, domain_metrics = None, [], None
    state = payload.get("domain_head")
    if not state:
        return
    labels = tuple(payload.get("domain_labels") or DOMAIN_KEYS)
    head_config = payload.get("domain_head_config") or {}
    head = build_domain_head(state, in_features=int(head_config.get("in_features", 512)),
                             labels=labels, hidden=int(head_config.get("hidden", 256)),
                             dropout=float(head_config.get("dropout", 0.2)))
    domain_head = head.to(DEVICE).eval()
    domain_labels = list(labels)
    domain_metrics = payload.get("domain_metrics")


def _domain_fit(score: float) -> dict:
    """Nearest trained domain on the same fake-class score scale."""
    def nearest(kind: str) -> dict | None:
        pool = [row for row in domain_rows
                if row["kind"] == kind and row["mean_fake_probability"] is not None]
        if not pool:
            return None
        best = min(pool, key=lambda row: abs(score - float(row["mean_fake_probability"])))
        return {"key": best["key"], "label": best["label"],
                "mean_fake_score_percent": round(float(best["mean_fake_probability"]) * 100, 2),
                "distance_points": round(abs(score - float(best["mean_fake_probability"])) * 100, 2)}

    return {"nearest_fake": nearest("fake"), "nearest_real": nearest("real"),
            "basis": "distance between this image's fake-class score and the average score the checkpoint produced on each trained domain",
            "caveat": "Score proximity, not a classifier output. A trained domain head replaces this when the checkpoint has one."}


def _resolve_verdict(fake_score: float, is_fake_like: bool, review_required: bool,
                     domain_predictions: list[dict] | None) -> dict:
    """One answer, not two. The binary head and the domain head must agree.

    Every branch states what the engine actually concluded, and disagreement
    between the two heads becomes an explicit review state rather than a page
    that says "unconfirmed" above a domain guess.
    """
    threshold = float(validation_threshold or 0)
    top = domain_predictions[0] if domain_predictions else None
    fake_percent = round(fake_score * 100, 2)
    threshold_percent = round(threshold * 100, 2)
    if top is not None and top["kind"] == "real" and is_fake_like:
        return {"code": "conflict", "tone": "review", "headline": "CONFLICTING SIGNALS",
                "detail": (f"Fake-class score {fake_percent}% is above the {threshold_percent}% cutoff, "
                           f"but the six-way head places this closest to {top['label']} "
                           f"({top['probability_percent']}%). Treat as unverified and review by hand.")}
    if top is not None and top["kind"] == "fake" and not is_fake_like:
        return {"code": "conflict", "tone": "review", "headline": "CONFLICTING SIGNALS",
                "detail": (f"Fake-class score {fake_percent}% is below the {threshold_percent}% cutoff, "
                           f"but the six-way head places this closest to {top['label']} "
                           f"({top['probability_percent']}%). Treat as unverified and review by hand.")}
    if is_fake_like:
        detail = (f"Fake-class score {fake_percent}% crossed the {threshold_percent}% cutoff." +
                  (f" Most like {top['label']} ({top['probability_percent']}%)." if top else ""))
        return {"code": "fake-like", "tone": "fake", "headline": "AI-GENERATED OR MANIPULATED",
                "detail": detail}
    if top is not None:
        return {"code": "not-detected", "tone": "real", "headline": "NOT DETECTED AS SYNTHETIC",
                "detail": (f"Fake-class score {fake_percent}% is below the {threshold_percent}% cutoff and the "
                           f"six-way head places this closest to {top['label']} "
                           f"({top['probability_percent']}%). This is the engine's reading, not proof of authenticity.")}
    return {"code": "review-required" if review_required else "below-threshold",
            "tone": "review" if review_required else "real",
            "headline": "UNCONFIRMED — REVIEW" if review_required else "NO MANIPULATION SIGNAL",
            "detail": (f"Fake-class score {fake_percent}% is below the {threshold_percent}% cutoff. "
                       "Fail-closed mode does not present a below-threshold result as real.")}


def _domain_predictions(embeddings: torch.Tensor) -> list[dict] | None:
    """Softmax of the six-way head on the mean embedding across views."""
    if domain_head is None:
        return None
    with torch.inference_mode():
        logits = domain_head(embeddings.mean(dim=0, keepdim=True).to(DEVICE).float())
        probabilities = torch.softmax(logits, dim=-1)[0].cpu().tolist()
    rows = [{"key": key, "label": DOMAIN_LABELS.get(key, key),
             "kind": DOMAIN_KINDS.get(key, "fake"),
             "probability_percent": round(float(probability) * 100, 2)}
            for key, probability in zip(domain_labels, probabilities)]
    return sorted(rows, key=lambda row: row["probability_percent"], reverse=True)


@app.on_event("startup")
def load_checkpoint() -> None:
    global model, validation_threshold, checkpoint_epoch, load_error
    if not CHECKPOINT.is_file():
        load_error = f"Checkpoint not found: {CHECKPOINT}"
        return
    try:
        payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        config = payload["config"]
        if config.get("architecture") != "hybrid" or config.get("input_mode") != "hybrid":
            raise ValueError("Checkpoint is not the expected hybrid RGB + forensic model")
        instance = OracleHybridDetector(width=int(config.get("width", 128)), blocks=int(config.get("blocks", 3)),
                                        grid_size=int(config.get("grid_size", 14)), attention=config.get("attention", "complex"), pretrained=False)
        instance.load_state_dict(payload["model"], strict=True)
        instance.to(DEVICE).eval()
        model = instance
        validation_threshold = float(payload["validation_threshold"])
        checkpoint_epoch = int(payload["epoch"])
        _load_domain_rows(payload)
        _load_domain_head(payload)
        load_error = None
    except Exception as exc:
        model = None
        load_error = f"{type(exc).__name__}: {exc}"


def _check_loaded() -> None:
    if model is None or validation_threshold is None:
        raise HTTPException(503, "The Oracle model is not loaded. Check /api/health.")


def _view_centers(size: tuple[int, int]) -> list[tuple[float, float]]:
    width, height = size
    if width > height * 1.15:
        return [(0.5, 0.5), (0.25, 0.5), (0.75, 0.5)]
    if height > width * 1.15:
        return [(0.5, 0.5), (0.5, 0.25), (0.5, 0.75)]
    return [(0.5, 0.5), (0.25, 0.5), (0.75, 0.5), (0.5, 0.25), (0.5, 0.75)]


def _features_for_view(image: Image.Image, ela_image: Image.Image, center: tuple[float, float]) -> torch.Tensor:
    method = Image.Resampling.BICUBIC
    rgb_image = ImageOps.fit(image, (IMAGE_SIZE, IMAGE_SIZE), method=method, centering=center)
    view_ela = ImageOps.fit(ela_image, (IMAGE_SIZE, IMAGE_SIZE), method=method, centering=center)
    rgb = torch.from_numpy(np.asarray(rgb_image, dtype=np.float32).copy()).permute(2, 0, 1).unsqueeze(0).div_(255.0)
    ela = torch.from_numpy(np.asarray(view_ela, dtype=np.float32).copy()).unsqueeze(0).unsqueeze(0).div_(255.0)
    return torch.cat((rgb, forensic_features(rgb, ela)), dim=1)


def _letterbox(image: Image.Image, mode: str, fill: int | tuple[int, ...]) -> Image.Image:
    """Preserve the complete frame without changing Oracle's 224x224 input."""
    contained = ImageOps.contain(image, (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.BICUBIC)
    canvas = Image.new(mode, (IMAGE_SIZE, IMAGE_SIZE), color=fill)
    left = (IMAGE_SIZE - contained.width) // 2
    top = (IMAGE_SIZE - contained.height) // 2
    canvas.paste(contained, (left, top))
    return canvas


def _features_for_full_frame(image: Image.Image, ela_image: Image.Image) -> torch.Tensor:
    rgb_image = _letterbox(image, "RGB", (127, 127, 127))
    view_ela = _letterbox(ela_image, "L", 0)
    rgb = torch.from_numpy(np.asarray(rgb_image, dtype=np.float32).copy()).permute(2, 0, 1).unsqueeze(0).div_(255.0)
    ela = torch.from_numpy(np.asarray(view_ela, dtype=np.float32).copy()).unsqueeze(0).unsqueeze(0).div_(255.0)
    return torch.cat((rgb, forensic_features(rgb, ela)), dim=1)


def image_to_model_views(raw: bytes) -> tuple[torch.Tensor, tuple[int, int], list[str]]:
    try:
        with Image.open(io.BytesIO(raw)) as opened:
            opened.verify()
        with Image.open(io.BytesIO(raw)) as opened:
            image = opened.convert("RGB")
            original_size = image.size
            if original_size[0] * original_size[1] > MAX_IMAGE_PIXELS:
                raise HTTPException(413, f"Image exceeds {MAX_IMAGE_PIXELS:,} pixels")
        ela_source = jpeg_error_level(image)
        ela_pixels = (ela_source.squeeze(0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
        ela_image = Image.fromarray(ela_pixels, mode="L")
        centers = _view_centers(original_size)
        # Full-frame coverage is first; the remaining views retain the exact
        # training-matched crop/forensic construction used by the checkpoint.
        features = [_features_for_full_frame(image, ela_image)]
        features.extend(_features_for_view(image, ela_image, c) for c in centers)
        names = ["full-frame-letterbox"] + [f"crop-{i + 1}" for i in range(len(centers))]
        return torch.cat(features, dim=0), original_size, names
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, "Could not decode this image. Try a JPEG, PNG, WebP, or BMP file.") from exc


@app.get("/api/health")
def health() -> dict:
    gpu_name = torch.cuda.get_device_name(DEVICE) if DEVICE.type == "cuda" else None
    gpu_memory_gb = round(torch.cuda.get_device_properties(DEVICE).total_memory / 2**30, 2) if DEVICE.type == "cuda" else None
    return {"status": "ready" if model is not None else "unavailable", "model": "oracle-hybrid-image", "device": str(DEVICE),
            "gpu_name": gpu_name, "gpu_memory_gb": gpu_memory_gb, "checkpoint_epoch": checkpoint_epoch,
            "fail_closed": FAIL_CLOSED, "error": load_error}


@app.get("/api/model")
def model_card() -> dict:
    return {"name": "The Oracle Hybrid Image Detector", "checkpoint_epoch": checkpoint_epoch,
            "domain_head": {"available": domain_head is not None, "labels": domain_labels,
                            "metrics": domain_metrics},
            "threshold": validation_threshold,
            "threshold_percent": round(float(validation_threshold or 0) * 100, 2) if validation_threshold is not None else None,
            "fail_closed": FAIL_CLOSED, "decision_rule": "fake_score >= validation-selected threshold",
            "input": "multi-view RGB + 6 forensic maps", "processed_size": IMAGE_SIZE,
            "max_batch_images": MAX_BATCH_IMAGES, "max_bytes": MAX_UPLOAD_BYTES,
            "head": "binary real/fake; trained domains are reported as measured reliability, not identified per image",
            "score_basis": "fake-class softmax score, not calibrated confidence",
            "domain_split": domain_split, "domains": domain_rows}


def _review_result(error: str) -> dict:
    return {"label": "review-required", "flagged_for_review": True,
            "decision_text": "could not be processed; flagged for review", "fake_score": None, "real_score": None,
            "verdict": {"code": "review-required", "tone": "review", "headline": "NOT PROCESSED",
                        "detail": "The input could not be decoded, so no score was produced."},
            "fake_score_percent": None, "threshold": validation_threshold,
            "threshold_percent": round(float(validation_threshold or 0) * 100, 2), "processing_error": error,
            "domain_predictions": None, "domain_head_available": domain_head is not None,
            "device": str(DEVICE), "gpu_name": torch.cuda.get_device_name(DEVICE) if DEVICE.type == "cuda" else None,
            "notice": "The input could not be processed. It was flagged for review; no fake score was invented."}


def _analyze_raw(raw: bytes) -> dict:
    _check_loaded()
    features, (width, height), centers = image_to_model_views(raw)

    def aggregate(batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.inference_mode():
            logits = model(batch.to(DEVICE, non_blocking=True)).float()  # type: ignore[union-attr]
            mean_logits = logits.mean(dim=0, keepdim=True)
            return mean_logits, torch.softmax(mean_logits, dim=-1)[0]

    try:
        _, probabilities = aggregate(features)
        fake_score = float(probabilities[1].cpu())
        with torch.inference_mode():
            embeddings = model.forward_penultimate(features.to(DEVICE, non_blocking=True)).float()  # type: ignore[union-attr]
        domain_predictions = _domain_predictions(embeddings)
        if not (0.0 <= fake_score <= 1.0):
            raise HTTPException(503, "The model produced an invalid score for this image.")
        with torch.inference_mode():
            view_scores = torch.softmax(model(features.to(DEVICE, non_blocking=True)).float(), dim=-1)[:, 1]  # type: ignore[union-attr]
        groups = (("RGB appearance", 0, 3), ("Texture and frequency", 3, 6), ("Color and compression", 6, 9))
        sensitivity = []
        for name, start, stop in groups:
            ablated = features.clone()
            if name == "RGB appearance":
                ablated[:, start:stop] = model.rgb_mean.detach().to(device=ablated.device, dtype=ablated.dtype)  # type: ignore[union-attr]
            else:
                ablated[:, start:stop] = 0
            _, masked = aggregate(ablated)
            masked_score = float(masked[1].cpu())
            delta = round((fake_score - masked_score) * 100, 2)
            sensitivity.append({"family": name, "score_change_points": delta, "masked_fake_score_percent": round(masked_score * 100, 2),
                                "direction": "no material change" if abs(delta) < .01 else "raises fake-like score" if delta > 0 else "lowers fake-like score"})
    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        raise HTTPException(503, "The GPU ran out of memory during scoring. Close other GPU-heavy apps and retry.") from exc

    is_fake_like = fake_score >= validation_threshold  # type: ignore[operator]
    review_required = FAIL_CLOSED and not is_fake_like
    strongest = max(sensitivity, key=lambda item: abs(item["score_change_points"]))
    shift = strongest["score_change_points"]
    view_spread = float((view_scores.max() - view_scores.min()).cpu())
    domain_shift = view_spread >= DOMAIN_VIEW_SPREAD
    why = ("Neutralizing the tested signal families did not materially change the score." if abs(shift) < .01 else
           f"Removing {strongest['family']} {'lowered' if shift > 0 else 'raised'} the fake-class score by {abs(shift):.2f} points.")
    return {"label": "fake-like" if is_fake_like else ("review-required" if review_required else "not-flagged"),
            "flagged_for_review": review_required,
            "decision_text": "fake-like threshold crossed" if is_fake_like else "below threshold; authenticity not established; review required",
            "device": str(DEVICE), "gpu_name": torch.cuda.get_device_name(DEVICE) if DEVICE.type == "cuda" else None,
            "fake_score": fake_score, "real_score": 1 - fake_score, "fake_score_percent": round(fake_score * 100, 2),
            "threshold": validation_threshold, "threshold_percent": round(validation_threshold * 100, 2),
            "domain_shift": domain_shift,
            "image": {"width": width, "height": height, "processed_size": IMAGE_SIZE},
        "analysis": {
            "views": len(centers), "view_names": centers,
            "aggregation": "mean logits across full-frame letterbox and aspect-aware overlapping crops",
            "view_scores_percent": [round(float(v.cpu()) * 100, 2) for v in view_scores],
            "view_spread_points": round(view_spread * 100, 2),
            "domain_shift": domain_shift,
            "domain_shift_reason": (
                "views disagree materially; treat the aggregate as out-of-distribution review"
                if domain_shift
                else "no material view disagreement detected"
            ),
        },
            "model": {"name": "The Oracle Hybrid Image Detector", "checkpoint_epoch": checkpoint_epoch, "input": "multi-view image",
                      "decision_rule": "fake_score >= validation-selected threshold; fail-closed review for every other result"},
            "why": {"method": "input-family ablation sensitivity across views", "summary": why, "items": sensitivity,
                    "caveat": "These are model-sensitivity checks, not proof that a specific edit caused the classification."},
            "domain": _domain_fit(fake_score),
            "domain_predictions": domain_predictions,
            "domain_head_available": domain_head is not None,
            "verdict": _resolve_verdict(fake_score, is_fake_like, review_required, domain_predictions),
            "domain_head_confidence": ("low" if domain_predictions and domain_predictions[0]["probability_percent"] < 40
                                       else "moderate" if domain_predictions and domain_predictions[0]["probability_percent"] < 65
                                       else "high" if domain_predictions else None),
            "notice": "The Oracle checkpoint and architecture are unchanged. A below-threshold result is never proof of authenticity; fail-closed mode marks it for review."}


@app.post("/api/predict")
async def predict(image: UploadFile = File(...)) -> dict:
    _check_loaded()
    if (image.content_type or "").lower() not in {"image/jpeg", "image/png", "image/webp", "image/bmp"}:
        raise HTTPException(415, "Upload a JPEG, PNG, WebP, or BMP image.")
    raw = await image.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Image must be at most {MAX_UPLOAD_BYTES // 2**20} MB")
    if not raw:
        raise HTTPException(400, "The uploaded file is empty")
    try:
        return _analyze_raw(raw)
    except HTTPException as exc:
        if exc.status_code in {400, 413, 415}:
            return _review_result(str(exc.detail))
        raise


@app.post("/api/predict-batch")
async def predict_batch(images: list[UploadFile] = File(...)) -> dict:
    _check_loaded()
    if not images:
        raise HTTPException(400, "Upload at least one image.")
    if len(images) > MAX_BATCH_IMAGES:
        raise HTTPException(413, f"Upload at most {MAX_BATCH_IMAGES} images per analysis.")
    allowed = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
    items, total_bytes = [], 0
    for image in images:
        if (image.content_type or "").lower() not in allowed:
            raise HTTPException(415, "Upload only JPEG, PNG, WebP, or BMP images.")
        raw = await image.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"Each image must be at most {MAX_UPLOAD_BYTES // 2**20} MB")
        total_bytes += len(raw)
        if total_bytes > MAX_BATCH_BYTES:
            raise HTTPException(413, f"The combined upload must be at most {MAX_BATCH_BYTES // 2**20} MB")
        try:
            result = _analyze_raw(raw)
        except HTTPException as exc:
            if exc.status_code not in {400, 413, 415}:
                raise
            result = _review_result(str(exc.detail))
        result["filename"] = image.filename or f"image-{len(items) + 1}"
        items.append(result)
    scores = [item["fake_score"] for item in items if item["fake_score"] is not None]
    fake_like = [item for item in items if item["label"] == "fake-like"]
    review = [item for item in items if item.get("flagged_for_review")]
    attention = fake_like + [item for item in review if item not in fake_like]
    domain_shift = [item for item in items if item.get("domain_shift") or item.get("analysis", {}).get("domain_shift")]
    return {"count": len(items), "items": items,
            "summary": {"flagged_count": len(attention), "fake_like_count": len(fake_like), "review_required_count": len(review),
                        "domain_shift_count": len(domain_shift),
                        "not_flagged_count": len(items) - len(attention), "max_fake_score": max(scores) if scores else None,
                        "max_fake_score_percent": round(max(scores) * 100, 2) if scores else None,
                        "mean_fake_score": sum(scores) / len(scores) if scores else None,
                        "mean_fake_score_percent": round(sum(scores) / len(scores) * 100, 2) if scores else None},
            "device": str(DEVICE), "gpu_name": torch.cuda.get_device_name(DEVICE) if DEVICE.type == "cuda" else None,
            "threshold": validation_threshold, "threshold_percent": round(validation_threshold * 100, 2),
            "model": "The Oracle Hybrid Image Detector", "checkpoint_epoch": checkpoint_epoch, "fail_closed": FAIL_CLOSED}


LOCAL_WEB_DIR = PROJECT_DIR / "web" / "public"
if LOCAL_WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=LOCAL_WEB_DIR, html=True), name="oracle-web")
