"""Manifest validation and synchronized paired video/audio loading."""

from __future__ import annotations

import csv
import json
import math
import random
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset


LABELS = {"real": 0, "authentic": 0, "0": 0,
          "fake": 1, "manipulated": 1, "synthetic": 1, "1": 1}
SPLIT_ALIASES = {"val": "validation", "valid": "validation"}
REQUIRED_COLUMNS = {
    "video_path", "audio_path", "video_label", "audio_label", "split",
    "source_group", "identity_group",
}


def _parse_label(value: str, field: str, line: int) -> int:
    label = LABELS.get(str(value).strip().lower())
    if label is None:
        raise ValueError(f"Invalid {field}={value!r} at manifest row {line}; use real/fake or 0/1")
    return label


def read_manifest(path: str | Path) -> list[dict[str, Any]]:
    """Read paths, labels and split groups; resolve media paths relative to CSV."""
    manifest = Path(path).resolve()
    with manifest.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
            missing = sorted(REQUIRED_COLUMNS - set(reader.fieldnames or []))
            raise ValueError(f"Manifest missing required columns: {missing}")
        rows = []
        for line, raw in enumerate(reader, start=2):
            row = {key: (value or "").strip() for key, value in raw.items() if key}
            split = row.get("split", "").lower()
            split = SPLIT_ALIASES.get(split, split)
            if split not in {"train", "validation", "test"}:
                raise ValueError(f"Invalid split={split!r} at manifest row {line}")
            for group_key in ("source_group", "identity_group"):
                if not row.get(group_key):
                    raise ValueError(f"{group_key} is required at manifest row {line}; use a stable ID")
            parsed = dict(row)
            parsed["split"] = split
            for media_key in ("video_path", "audio_path"):
                value = row.get(media_key, "")
                if not value:
                    raise ValueError(f"{media_key} is required at manifest row {line}; v1 trains paired AV")
                media_path = Path(value)
                if not media_path.is_absolute():
                    media_path = manifest.parent / media_path
                media_path = media_path.resolve()
                if not media_path.is_file():
                    raise FileNotFoundError(f"Missing {media_key} at row {line}: {media_path}")
                parsed[media_key] = media_path
            parsed["video_label"] = _parse_label(row.get("video_label", ""), "video_label", line)
            parsed["audio_label"] = _parse_label(row.get("audio_label", ""), "audio_label", line)
            joint = row.get("joint_label", "")
            parsed["joint_label"] = (_parse_label(joint, "joint_label", line)
                                     if joint else max(parsed["video_label"], parsed["audio_label"]))
            try:
                parsed["audio_offset_sec"] = float(row.get("audio_offset_sec", "0") or 0)
            except ValueError as exc:
                raise ValueError(f"Invalid audio_offset_sec at manifest row {line}") from exc
            rows.append(parsed)
    if not rows:
        raise ValueError(f"Empty manifest: {manifest}")
    validate_splits(rows)
    return rows


def validate_splits(rows: list[dict[str, Any]]) -> None:
    """Fail on missing splits, single-class heads, or identity/source leakage."""
    by_split = {name: [row for row in rows if row["split"] == name]
                for name in ("train", "validation", "test")}
    empty = [name for name, group in by_split.items() if not group]
    if empty:
        raise ValueError(f"Manifest has empty splits: {empty}")
    for key in ("source_group", "identity_group"):
        memberships: dict[str, set[str]] = {}
        for split, group in by_split.items():
            for row in group:
                # A row can belong to multiple source/identity groups (for
                # example, a swap links both source and target identities).
                for group_id in (part.strip() for part in row[key].split("|")):
                    if group_id:
                        memberships.setdefault(group_id, set()).add(split)
        overlap = [group_id for group_id, splits in memberships.items() if len(splits) > 1]
        if overlap:
            raise ValueError(f"{key} leakage across splits ({len(overlap)} IDs), examples={overlap[:5]}")
    for split, group in by_split.items():
        for label_key in ("video_label", "audio_label", "joint_label"):
            labels = {row[label_key] for row in group}
            if labels != {0, 1}:
                raise ValueError(f"{split} split needs both classes for {label_key}; found {sorted(labels)}")


class PairedAVDataset(Dataset):
    """Decode synchronized clips and mono audio crops from a validated manifest."""

    def __init__(self, rows: list[dict[str, Any]], split: str, *, frames: int = 12,
                 image_size: int = 160, clip_seconds: float = 3.0,
                 sample_rate: int = 16_000, seed: int = 42):
        self.rows = [row for row in rows if row["split"] == split]
        if not self.rows:
            raise ValueError(f"No rows for split {split!r}")
        if frames < 2 or image_size < 32 or clip_seconds <= 0 or sample_rate < 8_000:
            raise ValueError("frames>=2, image_size>=32, clip_seconds>0 and sample_rate>=8000 required")
        self.frames = frames
        self.image_size = image_size
        self.clip_seconds = clip_seconds
        self.sample_rate = sample_rate
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.rows)

    def _decode_video(self, path: Path, row_index: int) -> tuple[np.ndarray, float]:
        ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
        if not ffmpeg or not ffprobe:
            raise RuntimeError("FFmpeg and ffprobe are required; install FFmpeg and ensure both are on PATH")
        probe = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
             "format=duration:stream=duration", "-of", "json", str(path)],
            check=True, capture_output=True, text=True,
        )
        metadata = json.loads(probe.stdout)
        durations = [float(stream["duration"]) for stream in metadata.get("streams", [])
                     if stream.get("duration") not in (None, "N/A")]
        if not durations:
            value = metadata.get("format", {}).get("duration")
            if value not in (None, "N/A"):
                durations = [float(value)]
        if not durations or not math.isfinite(durations[0]) or durations[0] <= 0:
            raise RuntimeError(f"Invalid video duration: {path}")
        duration = durations[0]
        available = min(self.clip_seconds, duration)
        max_start = max(0.0, duration - available)
        if self.rows[row_index]["split"] == "train" and max_start > 0:
            rng = random.Random(self.seed + self.epoch * len(self.rows) + row_index)
            start = rng.uniform(0.0, max_start)
        else:
            start = max_start / 2.0
        vf = (f"fps={self.frames}/{available:.9f},"
              f"scale={self.image_size}:{self.image_size}:force_original_aspect_ratio=increase,"
              f"crop={self.image_size}:{self.image_size}")
        decoded = subprocess.run(
            [ffmpeg, "-v", "error", "-ss", f"{start:.9f}", "-i", str(path),
             "-t", f"{available:.9f}", "-vf", vf, "-frames:v", str(self.frames),
             "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
            check=True, capture_output=True,
        ).stdout
        frame_bytes = self.image_size * self.image_size * 3
        count = len(decoded) // frame_bytes
        if count < 1 or len(decoded) % frame_bytes:
            raise RuntimeError(f"FFmpeg returned invalid frame data for {path}")
        frames = np.frombuffer(decoded[:count * frame_bytes], dtype=np.uint8).reshape(
            count, self.image_size, self.image_size, 3
        )
        if count < self.frames:
            frames = np.concatenate((frames, np.repeat(frames[-1:], self.frames - count, axis=0)))
        elif count > self.frames:
            frames = frames[:self.frames]
        clip_start = start
        return frames.astype(np.float32) / 255.0, clip_start

    def _decode_audio(self, path: Path, clip_start: float, offset: float) -> np.ndarray:
        start = max(0.0, clip_start + offset)
        video_containers = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
        if path.suffix.lower() in video_containers:
            ffmpeg = shutil.which("ffmpeg")
            if not ffmpeg:
                raise RuntimeError("FFmpeg is required to extract audio from the paired video")
            decoded = subprocess.run(
                [ffmpeg, "-v", "error", "-ss", f"{start:.9f}", "-i", str(path),
                 "-t", f"{self.clip_seconds:.9f}", "-vn", "-ac", "1", "-ar",
                 str(self.sample_rate), "-f", "f32le", "pipe:1"],
                check=True, capture_output=True,
            ).stdout
            crop = np.frombuffer(decoded, dtype="<f4").copy()
        else:
            waveform, source_rate = sf.read(str(path), dtype="float32", always_2d=True)
            if waveform.size == 0 or source_rate < 1:
                raise RuntimeError(f"Empty or invalid audio: {path}")
            mono = waveform.mean(axis=1)
            source_start = int(round(start * source_rate))
            desired_source_count = int(round(self.clip_seconds * source_rate))
            crop = mono[source_start:source_start + desired_source_count]
            if source_rate != self.sample_rate:
                divisor = math.gcd(int(source_rate), self.sample_rate)
                crop = resample_poly(crop, self.sample_rate // divisor,
                                     int(source_rate) // divisor).astype(np.float32)
        desired_count = int(round(self.clip_seconds * self.sample_rate))
        if crop.size < desired_count:
            crop = np.pad(crop, (0, desired_count - crop.size))
        else:
            crop = crop[:desired_count]
        return np.clip(crop, -1.0, 1.0).astype(np.float32, copy=False)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        video, start = self._decode_video(row["video_path"], index)
        audio = self._decode_audio(row["audio_path"], start, row["audio_offset_sec"])
        video = torch.from_numpy(video).permute(0, 3, 1, 2).contiguous()
        return {
            "video": video,
            "audio": torch.from_numpy(audio),
            "video_label": torch.tensor(row["video_label"], dtype=torch.float32),
            "audio_label": torch.tensor(row["audio_label"], dtype=torch.float32),
            "joint_label": torch.tensor(row["joint_label"], dtype=torch.float32),
            "video_path": str(row["video_path"]),
            "audio_path": str(row["audio_path"]),
            "source_group": row["source_group"],
            "identity_group": row["identity_group"],
            "generator": row.get("generator", "") or "unspecified",
        }
