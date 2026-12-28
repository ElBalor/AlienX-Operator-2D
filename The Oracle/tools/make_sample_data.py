"""Generate a tiny synthetic sample dataset for The Oracle.

Produces ``data/sample/`` with images and audio files plus train/val manifests
so the whole pipeline (train.py, demo.py) can run end-to-end without any
network download. The labels are manipulation-type indices (see
``oracle.MANIPULATION_TYPES``), not just real/fake.

    python tools/make_sample_data.py --out data/sample --n 12
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import csv
import math
import random
import numpy as np
import torch
import torchaudio
from PIL import Image, ImageDraw

from oracle.dataset import ClipRecord, write_manifest

MANIPULATION_TYPES = ("real", "deepfake", "face2face", "faceswap", "neuraltextures")


def _make_image(out_path: Path, cls: int, idx: int, size: int = 128) -> None:
    """Synthetic image whose low-level statistics differ by manipulation class."""
    rng = np.random.default_rng(cls * 1000 + idx)
    arr = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    # Class-specific structure so the model has something to separate.
    if cls == 0:  # real: smooth gradient
        yy, xx = np.meshgrid(np.linspace(0, 1, size), np.linspace(0, 1, size), indexing="ij")
        arr = (128 + 80 * np.sin(2 * np.pi * (xx + yy))).astype(np.uint8)[:, :, None].repeat(3, axis=2)
    elif cls == 1:  # deepfake: blocky
        arr = (arr // 32 * 32).astype(np.uint8)
    elif cls == 2:  # face2face: high contrast edges
        arr = np.clip(arr.astype(int) + 60 * (arr > 128), 0, 255).astype(np.uint8)
    elif cls == 3:  # faceswap: colour shift
        arr[:, :, 0] = np.clip(arr[:, :, 0].astype(int) + 40, 0, 255).astype(np.uint8)
    else:  # neuraltextures: noise
        arr = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    Image.fromarray(arr).save(out_path)


def _make_audio(out_path: Path, cls: int, idx: int, sr: int = 16000, seconds: float = 2.0) -> None:
    t = torch.linspace(0, seconds, int(sr * seconds))
    if cls == 0:  # real: clean tone
        wav = 0.5 * torch.sin(2 * math.pi * 220 * t)
    else:  # fake: tone + noise + discontinuity
        wav = 0.5 * torch.sin(2 * math.pi * 220 * t) + 0.2 * torch.randn_like(t)
        wav[::sr // 4] = 0.0
    torchaudio.save(str(out_path), wav.unsqueeze(0), sr)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/sample"))
    parser.add_argument("--n", type=int, default=12, help="clips per class")
    args = parser.parse_args()

    root = args.out
    img_dir = root / "images"
    aud_dir = root / "audio"
    img_dir.mkdir(parents=True, exist_ok=True)
    aud_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(0)
    records = []

    # Image-only rows: one per manipulation type.
    for cls in range(len(MANIPULATION_TYPES)):
        for i in range(args.n):
            p = img_dir / f"img_cls{cls}_{i:03d}.png"
            _make_image(p, cls, i)
            records.append(ClipRecord(
                path=str(p), video_label=cls, audio_label=None,
                group=f"img:{cls}:{i}",
            ))

    # Audio-only rows: real (0) vs fake (1).
    for cls in (0, 1):
        for i in range(args.n):
            p = aud_dir / f"aud_cls{cls}_{i:03d}.wav"
            _make_audio(p, cls, i)
            records.append(ClipRecord(
                path=str(p), video_label=None, audio_label=cls,
                group=f"aud:{cls}:{i}",
            ))

    # Split by group.
    rng.shuffle(records)
    split = int(0.8 * len(records))
    train_rows = records[:split]
    val_rows = records[split:]

    manifests = root / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    write_manifest(manifests / "train.csv", train_rows)
    write_manifest(manifests / "val.csv", val_rows)
    print(f"wrote {len(train_rows)} train / {len(val_rows)} val rows to {manifests}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
