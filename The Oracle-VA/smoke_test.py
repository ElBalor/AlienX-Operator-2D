"""Exercise Oracle-VA decode, training, checkpoint, and held-out evaluation plumbing.

The generated clips are synthetic fixtures. Metrics from this smoke run have no
meaning for deepfake detection quality.
"""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from oracle_va.model import OracleVAModel


def write_fixture_video(path: Path, seed: int) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg executable is missing from PATH")
    rng = np.random.default_rng(seed)
    frame_dir = path.parent / f"{path.stem}_frames"
    frame_dir.mkdir()
    for frame in range(4):
        image = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        image[:, :, frame % 3] = (image[:, :, frame % 3].astype(np.uint16) + frame * 16).clip(0, 255)
        Image.fromarray(image).save(frame_dir / f"frame_{frame:02d}.png")
    subprocess.run(
        [ffmpeg, "-v", "error", "-y", "-framerate", "4", "-i",
         str(frame_dir / "frame_%02d.png"), "-c:v", "mpeg4", "-q:v", "3",
         "-pix_fmt", "yuv420p", str(path)], check=True, capture_output=True,
    )
    return path


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU (no CUDA runtime)"
    print(f"Smoke device: {device_name}")
    model = OracleVAModel(width=32, temporal_layers=1, attention_heads=4).to(device)
    video = torch.rand(2, 2, 3, 32, 32, device=device)
    audio = torch.rand(2, 4_000, device=device)
    outputs = model(video=video, audio=audio)
    sum(logit.float().mean() for logit in outputs.values()).backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"PASS: audiovisual forward/backward on {device_name}")
    del outputs, audio, video, model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    script_root = Path(__file__).resolve().parent
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    source_dir = str(script_root / "src")
    env["PYTHONPATH"] = source_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    with tempfile.TemporaryDirectory(prefix="oracle_va_smoke_") as temp:
        root = Path(temp)
        rows = []
        patterns = ((0, 0, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1))
        for split in ("train", "validation", "test"):
            for index, (vlabel, alabel, jlabel) in enumerate(patterns):
                stem = f"{split}_{index}"
                video = write_fixture_video(root / f"{stem}.avi", 100 * len(split) + index)
                sample_rate = 16_000
                timeline = np.arange(sample_rate // 2, dtype=np.float32) / sample_rate
                audio = (0.1 * np.sin(2 * np.pi * (220 + 30 * index) * timeline)).astype(np.float32)
                audio_path = root / f"{stem}.wav"
                sf.write(audio_path, audio, sample_rate)
                av_path = root / f"{stem}.mkv"
                subprocess.run(
                    [shutil.which("ffmpeg"), "-v", "error", "-y", "-i", str(video),
                     "-i", str(audio_path), "-c:v", "copy", "-c:a", "aac", "-shortest",
                     str(av_path)], check=True, capture_output=True,
                )
                rows.append({
                    "video_path": str(av_path), "audio_path": str(av_path),
                    "video_label": vlabel, "audio_label": alabel, "joint_label": jlabel,
                    "source_group": f"source_{stem}", "identity_group": f"identity_{stem}",
                    "generator": "none" if not (vlabel or alabel) else f"fixture_gen_{index}",
                    "split": split, "audio_offset_sec": 0,
                })
        manifest = root / "manifest.csv"
        with manifest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        output = root / "run"
        command = [
            sys.executable, "-m", "oracle_va.train",
            "--manifest", str(manifest), "--output-dir", str(output),
            "--epochs", "1", "--patience", "0", "--batch-size", "2",
            "--gradient-accumulation", "1", "--workers", "0", "--frames", "4",
            "--image-size", "64", "--clip-seconds", "0.5", "--sample-rate", "16000",
            "--width", "32", "--temporal-layers", "1", "--attention-heads", "4",
            "--no-amp", "--device", device.type,
        ]
        training = subprocess.run(command, cwd=script_root, env=env,
                                  capture_output=True, text=True)
        print(training.stdout, end="")
        if training.returncode:
            print(training.stderr, end="")
            raise RuntimeError(f"Training smoke failed with exit code {training.returncode}")
        checkpoint = output / "best.pt"
        if not checkpoint.is_file():
            raise RuntimeError("Training smoke did not write best.pt")
        eval_command = [
            sys.executable, "-m", "oracle_va.evaluate",
            "--checkpoint", str(checkpoint), "--manifest", str(manifest),
            "--split", "test", "--output", str(output / "test_metrics.json"),
            "--batch-size", "2", "--workers", "0", "--device", device.type, "--no-amp",
        ]
        evaluation = subprocess.run(eval_command, cwd=script_root, env=env,
                                    capture_output=True, text=True)
        print(evaluation.stdout, end="")
        if evaluation.returncode:
            print(evaluation.stderr, end="")
            raise RuntimeError(f"Evaluation smoke failed with exit code {evaluation.returncode}")
        if not (output / "test_metrics.json").is_file():
            raise RuntimeError("Evaluation smoke did not write metrics")
        if not (output / "test_metrics_predictions.csv").is_file():
            raise RuntimeError("Evaluation smoke did not write predictions")
    print(f"PASS: decode, forward/backward, checkpoint save/load, and held-out evaluation plumbing on {device_name}")
    print("Synthetic fixture metrics are plumbing checks only; they are not model-quality results.")


if __name__ == "__main__":
    main()
