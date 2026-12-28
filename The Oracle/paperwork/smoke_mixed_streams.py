"""Smoke test: one training epoch on a mixed synthetic manifest.

Reproduces the Colab crash locally: audio-only clips (audio_label set,
video_label absent) mixed with video-only clips (video_label set,
audio_label absent). Before the mask fix this hits the ``-1`` sentinel inside
cross_entropy; on CPU that raises, on CUDA it is a device-side assert.

Run: python paperwork/smoke_mixed_streams.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import av
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / ".av_smoke" / "mixed"
CKPT = ROOT / "data" / "runs" / "oracle-finetune-v1" / "best.pt"


def write_wav(path: Path, seconds: float = 4.0, sr: int = 16000, tone: float = 220.0) -> None:
    t = np.arange(int(seconds * sr)) / sr
    wave = 0.25 * np.sin(2 * np.pi * tone * t)
    data = (wave * 32767).astype(np.int16)
    container = av.open(str(path), mode="w")
    stream = container.add_stream("pcm_s16le", rate=sr)
    stream.layout = "mono"
    frame = av.AudioFrame.from_ndarray(data.reshape(1, -1), format="s16", layout="mono")
    frame.sample_rate = sr
    for packet in stream.encode(frame):
        container.mux(packet)
    for packet in stream.encode(None):
        container.mux(packet)
    container.close()


def write_mp4(path: Path, frames: int = 24, size: int = 256) -> None:
    container = av.open(str(path), mode="w")
    stream = container.add_stream("mpeg4", rate=12)
    stream.width = size
    stream.height = size
    stream.pix_fmt = "yuv420p"
    rng = np.random.default_rng(0)
    for i in range(frames):
        img = np.zeros((size, size, 3), dtype=np.uint8)
        img[:, :, 0] = (i * 7) % 255
        img[40:200, 40:200] = rng.integers(0, 255, (160, 160, 3), dtype=np.uint8)
        frame = av.VideoFrame.from_ndarray(img, format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode(None):
        container.mux(packet)
    container.close()


def main() -> int:
    if not CKPT.is_file():
        print(f"missing checkpoint: {CKPT}")
        return 1
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True)

    rows = []
    # audio-only: video stream absent -> video_label blank
    for i, label in enumerate([0, 1, 0, 1]):
        p = TMP / f"audio_{i}_{label}.wav"
        write_wav(p, tone=200.0 + 40 * i)
        rows.append((p, "", str(label), f"audio{i}"))
    # video-only: audio stream absent -> audio_label blank
    for i, label in enumerate([0, 1]):
        p = TMP / f"video_{i}_{label}.mp4"
        write_mp4(p)
        rows.append((p, str(label), "", f"video{i}"))

    lines = ["path,video_label,audio_label,group"]
    for p, v, a, g in rows:
        lines.append(f"{p},{v},{a},{g}")
    train_csv = TMP / "train.csv"
    train_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(train_csv.read_text(encoding="utf-8"))

    cmd = [
        sys.executable, "finetune/train_av.py",
        "--checkpoint", str(CKPT),
        "--train", str(train_csv),
        "--val", str(train_csv),
        "--output", str(TMP / "run"),
        "--epochs", "1",
        "--batch-size", "2",
        "--frames", "4",
        "--image-size", "128",
        "--workers", "0",
        "--device", "cpu",
    ]
    print("running:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    print(proc.stdout[-4000:])
    if proc.returncode != 0:
        print("STDERR:\n" + proc.stderr[-4000:])
        print(f"FAILED rc={proc.returncode}")
        return proc.returncode
    saved = list((TMP / "run").glob("*.pt"))
    print("OK, saved:", [p.name for p in saved])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
