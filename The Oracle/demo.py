"""Score one image, video or audio file with a trained Oracle checkpoint.

    python demo.py --checkpoint runs/oracle/best.pt --input interview.mp4
    python demo.py --checkpoint runs/oracle/best.pt --input photo.jpg
    python demo.py --checkpoint runs/oracle/best.pt --input interview.mp4 \
                   --audio voice.wav --frames 16 --json

Prints the four decisions separately. A missing modality is reported as absent
rather than silently folded into the fused score, because "no audio track" and
"audio that sounds real" are different facts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from oracle import (MANIPULATION_PRESETS, MANIPULATION_TYPES,
                    load_checkpoint)  # noqa: E402
from oracle.audio_features import audio_evidence       # noqa: E402
from oracle.dataset import decode_clip, load_audio, sample_frames  # noqa: E402
from oracle.features import forensic_features          # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}


def _explain(result: dict, audio_present: bool, types) -> str:
    """Build a human-readable reason for the fused decision."""
    fused = result["fused"]["predicted"]
    conf = result["fused"]["confidence"]
    parts = [f"This is a {fused} (confidence {conf:.2f})."]
    head_preds = {h: result[h]["predicted"] for h in ("image", "video")}
    if audio_present:
        head_preds["audio"] = result["audio"]["predicted"]
    agreeing = [h for h, p in head_preds.items() if p == fused]
    if len(agreeing) == len(head_preds):
        parts.append("Image, video" + (" and audio" if audio_present else "")
                    + " heads agree.")
    else:
        disagreeing = [h for h, p in head_preds.items() if p != fused]
        parts.append("Heads disagree (" + ", ".join(disagreeing) + "); fused decision used.")
    if "video_spike_rate" in result:
        vr = result["video_spike_rate"]
        ar = result["audio_spike_rate"]
        if vr >= 0.5 or ar >= 0.5:
            parts.append(f"Physics-violation spikes are high (video {vr:.2f}, "
                         f"audio {ar:.2f}), indicating manipulated motion/speech.")
        else:
            parts.append(f"Physics-violation spikes are low (video {vr:.2f}, "
                         f"audio {ar:.2f}).")
    if not audio_present:
        parts.append("No audio track was present, so the audio head was absent.")
    parts.append("VERDICT: " + ("AUTHENTIC" if fused == "real" else "MANIPULATED") + ".")
    return " ".join(parts)


def score(model, *, rgb: torch.Tensor, forensic: torch.Tensor, audio: torch.Tensor,
          frames: int, audio_present: bool, device: torch.device,
          types=MANIPULATION_TYPES) -> dict:
    """Run one clip through the model and return probabilities per head."""
    rgb = rgb.unsqueeze(0).to(device)
    forensic = forensic.unsqueeze(0).to(device)
    audio = audio.unsqueeze(0).to(device)
    video_mask = torch.ones(1, dtype=torch.bool, device=device)
    audio_mask = torch.tensor([audio_present], dtype=torch.bool, device=device)
    with torch.no_grad():
        out = model(rgb, forensic, audio, video_mask=video_mask, audio_mask=audio_mask)
    result = {}
    for head in ("image", "video", "audio", "fused"):
        probability = torch.softmax(out[head].float(), dim=-1)[0]
        predicted = int(probability.argmax().item())
        result[head] = {
            "predicted": types[predicted] if predicted < len(types)
            else str(predicted),
            "confidence": float(probability[predicted]),
            "probabilities": {name: float(probability[i])
                              for i, name in enumerate(types)
                              if i < probability.numel()},
        }
    per_frame = torch.softmax(out["image_frames"].float(), dim=-1)[0]
    result["frames"] = [int(p.argmax().item()) for p in per_frame]
    if "video_spike_rate" in out:
        result["video_spike_rate"] = float(out["video_spike_rate"][0])
        result["audio_spike_rate"] = float(out["audio_spike_rate"][0])
    result["explanation"] = _explain(result, audio_present, types)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--audio", default=None,
                        help="separate audio file to pair with the video")
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--audio-seconds", type=float, default=4.0)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model, payload = load_checkpoint(args.checkpoint, map_location="cpu")
    types = (payload.get("manipulation_types")
             or MANIPULATION_PRESETS.get(payload.get("preset"))
             or getattr(model, "manipulation_types", None)
             or MANIPULATION_TYPES)
    types = tuple(types)
    model.to(device).eval()

    path = Path(args.input)
    if not path.is_file():
        raise SystemExit(f"input not found: {path}")
    suffix = path.suffix.lower()

    if suffix in IMAGE_SUFFIXES:
        frame = sample_frames(path, 1, args.image_size)
        rgb = frame.expand(args.frames, -1, -1, -1)
        blank = torch.zeros(1, 1, args.image_size, args.image_size)
        forensic = forensic_features(rgb[0:1], blank).expand(args.frames, -1, -1, -1)
        audio = torch.zeros(5, 64, 1)
        audio_present = False
    elif suffix in VIDEO_SUFFIXES:
        rgb, waveform = decode_clip(path, frames=args.frames, size=args.image_size,
                                    sample_rate=args.sample_rate,
                                    seconds=args.audio_seconds)
        if args.audio:
            waveform = load_audio(args.audio, args.sample_rate, args.audio_seconds)
        blank = torch.zeros(1, 1, args.image_size, args.image_size)
        forensic = torch.cat([forensic_features(rgb[i:i + 1], blank)
                              for i in range(rgb.shape[0])], dim=0)
        audio = (audio_evidence(waveform, args.sample_rate)[0] if waveform is not None
                 else torch.zeros(5, 64, 1))
        audio_present = waveform is not None
    elif suffix in AUDIO_SUFFIXES:
        waveform = load_audio(path, args.sample_rate, args.audio_seconds)
        audio = audio_evidence(waveform, args.sample_rate)[0]
        rgb = torch.zeros(args.frames, 3, args.image_size, args.image_size)
        forensic = torch.zeros(args.frames, 6, args.image_size, args.image_size)
        audio_present = True
    else:
        raise SystemExit(f"unsupported file type: {suffix}")

    result = score(model, rgb=rgb, forensic=forensic, audio=audio,
                   frames=args.frames, audio_present=audio_present, device=device,
                   types=types)

    if args.json:
        print(json.dumps({"input": str(path), "audio_present": audio_present,
                          "scores": result}, indent=2))
        return 0

    print(f"\nThe Oracle - {path.name}")
    print(f"  image : {result['image']['predicted']} "
          f"({result['image']['confidence']:.3f})")
    print(f"  video : {result['video']['predicted']} "
          f"({result['video']['confidence']:.3f})")
    if audio_present:
        print(f"  audio : {result['audio']['predicted']} "
              f"({result['audio']['confidence']:.3f})")
    else:
        print("  audio : absent")
    print(f"  FUSED : {result['fused']['predicted']} "
          f"({result['fused']['confidence']:.3f})")
    print(f"  WHY   : {result['explanation']}")
    if "video_spike_rate" in result:
        print(f"  physics violation: video spikes {result['video_spike_rate']:.3f}"
              f" | audio spikes {result['audio_spike_rate']:.3f}")
    verdict = ("AUTHENTIC" if result["fused"]["predicted"] == "real"
               else "MANIPULATED")
    print(f"  VERDICT          : {verdict}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
