"""Generate a small set of demo samples (image / audio / video) with labels.

Run from the project root:
    python demo/make_samples.py
Writes into demo/samples/.
"""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent / "samples"
OUT.mkdir(parents=True, exist_ok=True)

# 1. images
from PIL import Image, ImageDraw, ImageFilter

def make_image(path: Path, kind: str) -> None:
    rng = np.random.default_rng(hash(kind) & 0xFFFFFFFF)
    img = Image.new("RGB", (256, 256), (0, 0, 0))
    d = ImageDraw.Draw(img)
    if kind == "real":
        for _ in range(40):
            x, y = rng.integers(0, 256, 2)
            r = int(rng.integers(4, 18))
            c = tuple(int(v) for v in rng.integers(40, 220, 3))
            d.ellipse((x-r, y-r, x+r, y+r), fill=c)
        img = img.filter(ImageFilter.GaussianBlur(0.6))
    elif kind == "deepfake":
        # smooth plastic skin + sharp edges
        base = tuple(int(v) for v in rng.integers(120, 200, 3))
        img.paste(base, (0, 0, 256, 256))
        for _ in range(6):
            x, y = rng.integers(20, 236, 2)
            r = int(rng.integers(20, 50))
            d.ellipse((x-r, y-r, x+r, y+r), fill=tuple(int(v) for v in rng.integers(150, 230, 3)))
    elif kind == "faceswap":
        # half-and-half seam
        img.paste((180, 140, 120), (0, 0, 128, 256))
        img.paste((120, 160, 180), (128, 0, 256, 256))
        d.line((128, 0, 128, 256), fill=(0, 0, 0), width=2)
    img.save(path)

for kind in ("real", "deepfake", "faceswap"):
    make_image(OUT / f"sample_{kind}.png", kind)
    print("wrote", OUT / f"sample_{kind}.png")

# 2. audio
def make_audio(path: Path, kind: str) -> None:
    sr = 16000
    t = torch.linspace(0, 1.0, sr)
    if kind == "real":
        wav = 0.3 * torch.sin(2 * np.pi * 220 * t) + 0.05 * torch.randn(sr)
    else:
        # synthetic TTS-like: higher pitch + vibrato
        wav = 0.3 * torch.sin(2 * np.pi * 330 * t + 4 * torch.sin(2 * np.pi * 6 * t)) + 0.02 * torch.randn(sr)
    torchaudio.save(str(path), wav.unsqueeze(0), sr)

for kind in ("real", "deepfake"):
    make_audio(OUT / f"sample_{kind}.wav", kind)
    print("wrote", OUT / f"sample_{kind}.wav")

# 3. short video (mp4) with a few frames + audio
try:
    import av
    path = OUT / "sample_video.mp4"
    container = av.open(str(path), mode="w")
    stream = container.add_stream("libx264", rate=8)
    stream.width = 128
    stream.height = 128
    stream.pix_fmt = "yuv420p"
    for i in range(16):
        frame = np.zeros((128, 128, 3), dtype=np.uint8)
        frame[:, :, 0] = (i * 16) % 256
        frame[:, :, 1] = 80
        frame[:, :, 2] = 120
        vf = av.VideoFrame.from_ndarray(frame, format="rgb24")
        for pkt in stream.encode(vf):
            container.mux(pkt)
    for pkt in stream.encode(None):
        container.mux(pkt)
    container.close()
    print("wrote", path)
except Exception as e:
    print("video generation skipped:", e)

print("done ->", OUT)