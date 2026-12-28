#!/usr/bin/env python3
"""
Quick verification + image pick for the demo video.

1. Loads the calibrated checkpoint into the demo's api/best.pt.
2. Runs the explainer on one real and one generated image.
3. Prints p(fake), verdict, top forensic channels for each.

Run on Colab (CUDA) right before recording the demo, so you have fresh numbers
to narrate and you know the demo will behave.

Requires the oracle package on the PYTHONPATH (the repo root).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from oracle import OracleHybridDetector
from oracle.explain import explain_image, CHANNEL_DESCRIPTIONS

DRIVE = Path("/content/drive/MyDrive/The Oracle")
CALIBRATED = DRIVE / "data/runs/oracle-finetune-v1/best.calibrated.pt"
DEMO_API_BEST = REPO / "oracle-demo" / "api" / "best.pt"

print("calibrated checkpoint:", CALIBRATED, "exists:", CALIBRATED.is_file())
if CALIBRATED.is_file() and not DEMO_API_BEST.is_file():
    shutil.copyfile(CALIBRATED, DEMO_API_BEST)
    print("copied to demo api/best.pt")
elif DEMO_API_BEST.is_file():
    print("demo api/best.pt already present:", DEMO_API_BEST.stat().st_size, "bytes")

model = OracleHybridDetector(str(CALIBRATED))
print("model loaded. threshold:", getattr(model, "threshold", None))
print("detector threshold_calibration:", getattr(model, "threshold_calibration", None))

# --- pick images ---
REAL = REPO / "data" / "reality" / "real"
GEN = REPO / "data" / "reality" / "generated"
candidates_real = list(REAL.glob("*.jpg")) + list(REAL.glob("*.png")) if REAL.is_dir() else []
candidates_gen = list(GEN.glob("*.jpg")) + list(GEN.glob("*.png")) if GEN.is_dir() else []

print("\nreal candidates:", [p.name for p in candidates_real[:5]])
print("generated candidates:", [p.name for p in candidates_gen[:5]])


def summarize(path: Path) -> dict:
    result = explain_image(model, path.read_bytes())
    prob = float(result.get("probabilities", [0, 0])[1]) if "probabilities" in result else float(result.get("fake", 0))
    verdict = result.get("verdict", "?")
    channels = result.get("channels", [])
    top = sorted(channels, key=lambda c: abs(c.get("attribution", 0)), reverse=True)[:5]
    return {
        "path": path.name,
        "p(fake)": round(prob * 100, 2),
        "verdict": verdict,
        "top_channels": [
            {"name": c.get("name", "?"), "attribution": round(c.get("attribution", 0), 4)}
            for c in top
        ],
    }


if candidates_real and candidates_gen:
    real_path = candidates_real[0]
    gen_path = candidates_gen[0]
    print("\n===== REAL =====")
    r = summarize(real_path)
    for k, v in r.items():
        print(f"  {k}: {v}")
    print("\n===== GENERATED =====")
    g = summarize(gen_path)
    for k, v in g.items():
        print(f"  {k}: {v}")

    print("\n===== DEMO NARRATION NUMBERS =====")
    print(f"Real photo: p(fake) = {r['p(fake)']}% -> {r['verdict']}")
    print(f"  top channels: {', '.join(c['name'] for c in r['top_channels'])}")
    print(f"Generated image: p(fake) = {g['p(fake)']}% -> {g['verdict']}")
    print(f"  top channels: {', '.join(c['name'] for c in g['top_channels'])}")
else:
    print("\nNo real/generated image pair found under data/reality/. "
          "Download a pair first (e.g. via verify_reality.py) or point REAL/GEN "
          "at your own images.")
