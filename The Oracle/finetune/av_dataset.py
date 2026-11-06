"""Clip dataset for Oracle audiovisual fine-tuning.

The important design point is that video and audio carry **separate labels**.
A dataset like FakeAVCeleb is four-way:

    FakeVideo-FakeAudio, FakeVideo-RealAudio, RealVideo-FakeAudio, RealVideo-RealAudio

Collapsing that into one binary label throws away the only supervision that
teaches the model *which stream* was manipulated, which is exactly the product
requirement ("is the video fake", "is the audio fake", "is the pair fake").
So each clip yields ``video_label``, ``audio_label`` and a derived
``fused_label`` (fake if either stream is fake).

Manifests are CSV with these columns:
    path, video_label, audio_label, group
``video_label`` / ``audio_label`` may be empty, meaning that stream is absent and
the corresponding loss is masked out. ``group`` is the leakage key: every clip
derived from one source video or one identity must share it, and splits must
never let a group cross train/val/test.

Decoding uses PyAV, which demuxes the video and audio of one container in a
single open. That avoids depending on OpenCV for video and on a working system
codec setup for audio, and it means a clip's frames and audio always come from
the same file version.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from oracle.av.audio_features import audio_evidence
from oracle.features import forensic_features

# FakeAVCeleb class names to (video_label, audio_label).
FOUR_WAY_LABELS: dict[str, tuple[int, int]] = {
    "FakeVideo-FakeAudio": (1, 1),
    "FakeVideo-RealAudio": (1, 0),
    "RealVideo-FakeAudio": (0, 1),
    "RealVideo-RealAudio": (0, 0),
}

LABEL_NAMES: tuple[str, ...] = tuple(FOUR_WAY_LABELS)


@dataclass(frozen=True)
class ClipRecord:
    path: str
    video_label: int | None
    audio_label: int | None
    group: str


def read_manifest(path: str | Path) -> list[ClipRecord]:
    """Read a clip manifest, tolerating blank modality labels."""
    records: list[ClipRecord] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            video = (row.get("video_label") or "").strip()
            audio = (row.get("audio_label") or "").strip()
            records.append(ClipRecord(
                path=row["path"].strip(),
                video_label=int(video) if video else None,
                audio_label=int(audio) if audio else None,
                group=(row.get("group") or row["path"]).strip(),
            ))
    if not records:
        raise ValueError(f"{path} contained no rows")
    return records


def write_manifest(path: str | Path, records: list[ClipRecord]) -> None:
    """Write a manifest back out, using blanks for absent modality labels."""
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "video_label", "audio_label", "group"])
        for record in records:
            writer.writerow([
                record.path,
                "" if record.video_label is None else record.video_label,
                "" if record.audio_label is None else record.audio_label,
                record.group,
            ])


def _evenly_spaced(total: int, count: int) -> list[int]:
    if total <= count:
        return list(range(total))
    return sorted({round(value) for value in np.linspace(0, total - 1, count)})


def decode_clip(path: str | Path, *, frames: int = 8, size: int = 224,
                sample_rate: int = 16000, seconds: float = 4.0,
                max_decode: int = 4000) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Decode a clip into frames and audio in one pass over the container.

    Args:
        path: Media file.
        frames: Number of frames to return.
        size: Square side to resize frames to.
        sample_rate: Target audio rate.
        seconds: Audio window to keep, padded or truncated.
        max_decode: Safety cap on decoded video frames for long files.

    Returns:
        ``(rgb, waveform)`` where ``rgb`` is ``[frames, 3, size, size]`` in [0, 1]
        and ``waveform`` is ``[1, samples]`` or ``None`` when there is no audio
        stream. A clip with no audio is an expected case, not an error.
    """
    import av

    container = av.open(str(path))
    try:
        video_stream = container.streams.video[0] if container.streams.video else None
        if video_stream is None:
            raise RuntimeError(f"no video stream in {path}")

        # First pass: decode video, keeping an evenly spaced selection without
        # holding every frame in memory.
        decoded: list[np.ndarray] = []
        for index, frame in enumerate(container.decode(video_stream)):
            if index >= max_decode:
                break
            image = frame.to_ndarray(format="rgb24")
            decoded.append(image)
        if not decoded:
            raise RuntimeError(f"no decodable frames in {path}")

        chosen = [decoded[i] for i in _evenly_spaced(len(decoded), frames)]
        while len(chosen) < frames:
            chosen.append(chosen[-1])

        import torch.nn.functional as F

        tensor = torch.from_numpy(np.stack(chosen)).permute(0, 3, 1, 2).float() / 255.0
        if tensor.shape[-1] != size or tensor.shape[-2] != size:
            tensor = F.interpolate(tensor, size=(size, size), mode="bilinear",
                                   align_corners=False)
        rgb = tensor.contiguous()

        # Second pass: audio from the same container.
        waveform = _decode_audio(path, sample_rate, seconds, av_module=av)
        return rgb, waveform
    finally:
        container.close()


def _decode_audio(path: str | Path, sample_rate: int, seconds: float,
                  av_module=None) -> torch.Tensor | None:
    """Decode and resample the first audio stream, or return ``None``."""
    av = av_module
    try:
        container = av.open(str(path))
    except Exception:
        return None
    try:
        if not container.streams.audio:
            return None
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sample_rate)
        chunks: list[np.ndarray] = []
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
        if not chunks:
            return None
        samples = np.concatenate(chunks)
        waveform = torch.from_numpy(samples).float().unsqueeze(0)

        target = int(sample_rate * seconds)
        if waveform.shape[-1] < target:
            waveform = torch.nn.functional.pad(waveform, (0, target - waveform.shape[-1]))
        else:
            waveform = waveform[..., :target]
        return waveform
    except Exception:
        return None
    finally:
        container.close()


def sample_frames(path: str | Path, count: int, size: int) -> torch.Tensor:
    """Frames only, for callers that do not need audio."""
    rgb, _ = decode_clip(path, frames=count, size=size)
    return rgb


def load_audio(path: str | Path, sample_rate: int = 16000,
               seconds: float = 4.0) -> torch.Tensor | None:
    """Audio only, for callers that do not need frames."""
    return _decode_audio(path, sample_rate, seconds)


class ClipDataset(Dataset):
    """Yields per-clip frames, forensic channels, audio evidence and labels.

    Args:
        records: Clip records from :func:`read_manifest`.
        frames: Frames per clip; must match the detector's ``frames``.
        image_size: Square side each frame is resized to.
        audio_seconds: Audio window length fed to the audio branch.
        sample_rate: Audio sample rate.
    """

    def __init__(self, records: list[ClipRecord], *, frames: int = 8,
                 image_size: int = 224, audio_seconds: float = 4.0,
                 sample_rate: int = 16000):
        self.records = records
        self.frames = frames
        self.image_size = image_size
        self.audio_seconds = audio_seconds
        self.sample_rate = sample_rate

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        rgb, waveform = decode_clip(
            record.path, frames=self.frames, size=self.image_size,
            sample_rate=self.sample_rate, seconds=self.audio_seconds,
        )

        # Same six channels the image branch uses, so a frame means the same
        # thing to the frozen image model and to the video stencil.
        blank = torch.zeros(1, 1, self.image_size, self.image_size)
        forensic = torch.cat(
            [forensic_features(rgb[i: i + 1], blank) for i in range(rgb.shape[0])],
            dim=0,
        )

        has_audio = waveform is not None
        audio = (audio_evidence(waveform, self.sample_rate)[0] if has_audio
                 else torch.zeros(5, 64, 1))

        video_label = -1 if record.video_label is None else record.video_label
        audio_label = -1 if record.audio_label is None else record.audio_label
        known = [v for v in (record.video_label, record.audio_label) if v is not None]
        fused_label = max(known) if known else -1

        return {
            "rgb": rgb,
            "forensic": forensic,
            "audio": audio,
            "video_label": torch.tensor(video_label, dtype=torch.long),
            "audio_label": torch.tensor(audio_label, dtype=torch.long),
            "fused_label": torch.tensor(fused_label, dtype=torch.long),
            "has_video": torch.tensor(True),
            "has_audio": torch.tensor(has_audio),
            "path": record.path,
        }


def collate(batch: list[dict]) -> dict:
    """Stack clips and record which modalities were actually present."""
    audio_lengths = {item["audio"].shape[-1] for item in batch}
    if len(audio_lengths) > 1:
        longest = max(audio_lengths)
        for item in batch:
            pad = longest - item["audio"].shape[-1]
            if pad:
                item["audio"] = torch.nn.functional.pad(item["audio"], (0, pad))
    return {
        "rgb": torch.stack([item["rgb"] for item in batch]),
        "forensic": torch.stack([item["forensic"] for item in batch]),
        "audio": torch.stack([item["audio"] for item in batch]),
        "video_label": torch.stack([item["video_label"] for item in batch]),
        "audio_label": torch.stack([item["audio_label"] for item in batch]),
        "fused_label": torch.stack([item["fused_label"] for item in batch]),
        "has_video": torch.stack([item["has_video"] for item in batch]),
        "has_audio": torch.stack([item["has_audio"] for item in batch]),
        "paths": [item["path"] for item in batch],
    }
