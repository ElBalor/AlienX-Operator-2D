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

Two optional columns exist for **synthetic pairing**:
    audio_path, pairing
``audio_path`` takes the audio from a different file than the frames, which is
how a real video clip gets a fake audio track when no public dataset pairs the
two. ``pairing`` is ``synthetic`` on those rows so evaluation can report them as
their own slice instead of mixing them into the genuine both-stream numbers.

Decoding uses PyAV, which demuxes the video and audio of one container in a
single open. That avoids depending on OpenCV for video and on a working system
codec setup for audio, and it means a clip's frames and audio always come from
the same file version.
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from oracle.audio_features import audio_evidence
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
    # Synthetic pairing: decode audio from this file instead of ``path``.
    audio_path: str | None = None
    # "" for a real clip, "synthetic" when the audio track was paired in.
    pairing: str = ""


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
                audio_path=(row.get("audio_path") or "").strip() or None,
                pairing=(row.get("pairing") or "").strip(),
            ))
    if not records:
        raise ValueError(f"{path} contained no rows")
    return records


def write_manifest(path: str | Path, records: list[ClipRecord]) -> None:
    """Write a manifest back out, using blanks for absent modality labels."""
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "video_label", "audio_label", "group",
                         "audio_path", "pairing"])
        for record in records:
            writer.writerow([
                record.path,
                "" if record.video_label is None else record.video_label,
                "" if record.audio_label is None else record.audio_label,
                record.group,
                record.audio_path or "",
                record.pairing,
            ])


def add_synthetic_pairs(rows: list[ClipRecord], ratio: float, seed: int | str = 0,
                        split_name: str = "train") -> list[ClipRecord]:
    """Pair real video clips with a random fake audio clip.

    Neither of the sources used here pairs the two streams: the FF++ clips carry
    no audio track, and the audio dataset is audio-only. Without pairing, the
    cross-attention blocks only ever see one live stream plus a null token, so
    they cannot learn to fuse anything.

    Each added row decodes frames from the video file and audio from an
    unrelated *fake* clip, so it is ``video_label=0`` and ``audio_label=1``.
    Rows are tagged ``pairing="synthetic"`` and their group names both sources,
    so a split can never see the same pair twice across train and val. These are
    synthetic labels, not read-world deepfakes, which is why evaluation reports
    them as a separate slice instead of folding them into the both-stream score.

    Args:
        rows: Records for one split.
        ratio: Fraction of real-video rows to pair; ``0`` disables pairing.
        seed: Seed for the deterministic sample.
        split_name: Included in the seed so splits draw different pairs.

    Returns:
        ``rows`` followed by the new paired records.
    """
    if ratio <= 0 or not rows:
        return list(rows)
    fake_audio = [r for r in rows if r.video_label is None and r.audio_label == 1]
    real_video = [r for r in rows if r.video_label == 0 and r.audio_label is None]
    if not fake_audio or not real_video:
        return list(rows)
    wanted = min(int(round(len(real_video) * ratio)), len(fake_audio), len(real_video))
    rng = random.Random(f"{seed}:{split_name}:pair")
    pairs: list[ClipRecord] = []
    for video in rng.sample(real_video, wanted):
        audio = fake_audio[rng.randrange(len(fake_audio))]
        pairs.append(ClipRecord(
            path=video.path, video_label=0, audio_label=1,
            group=f"synth::{video.group}::{audio.group}",
            audio_path=audio.path, pairing="synthetic",
        ))
    return list(rows) + pairs


def _evenly_spaced(total: int, count: int) -> list[int]:
    if total <= count:
        return list(range(total))
    return sorted({round(value) for value in np.linspace(0, total - 1, count)})


def decode_clip(path: str | Path, *, frames: int = 8, size: int = 224,
                sample_rate: int = 16000, seconds: float = 4.0,
                max_decode: int = 1200) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Decode a clip into frames and audio in one pass over the container.

    Args:
        path: Media file.
        frames: Number of frames to return.
        size: Square side to resize frames to.
        sample_rate: Target audio rate.
        seconds: Audio window to keep, padded or truncated.
        max_decode: Safety cap on decoded video frames for long files.

    Memory matters here: holding every decoded frame of a 720p clip costs
    ~2.7 MB per frame, so a 10 s clip is over 1.5 GB in RAM before any tensor
    maths. Frames are therefore scaled to ``size`` as they come off the decoder,
    only the frames actually kept are retained, and decoding stops once the last
    wanted frame has been read. This is what keeps a batch of 8 HD clips from
    getting the process OOM-killed.

    Returns:
        ``(rgb, waveform)`` where ``rgb`` is ``[frames, 3, size, size]`` in [0, 1]
        and ``waveform`` is ``[1, samples]`` or ``None`` when there is no audio
        stream. A clip with no audio is an expected case, not an error.

        For audio-only files this function now returns the same dict-shaped tuple
        ``(rgb, waveform)`` used by :class:`ClipDataset`, where ``rgb`` is a blank
        frame stack and ``waveform`` is the decoded mono audio or ``None``.
    """
    import av

    container = av.open(str(path))
    try:
        video_stream = container.streams.video[0] if container.streams.video else None
        audio_stream = container.streams.audio[0] if container.streams.audio else None

        if video_stream is None and audio_stream is None:
            raise RuntimeError(f"no video or audio stream in {path}")

        # ---- video frames (may be absent for audio-only clips) ----
        if video_stream is not None:
            advertised = int(getattr(video_stream, "frames", 0) or 0)
            fps = float(video_stream.average_rate) if video_stream.average_rate else 25.0
            kept: list[np.ndarray] = []

            def _grab(frame) -> np.ndarray:
                # Scale in libswscale, before the array ever reaches Python:
                # rgb24 224x224 is ~150 KB instead of ~2.7 MB at 1080p.
                return frame.reformat(width=size, height=size, format="rgb24").to_ndarray()

            if advertised > 0:
                # Seek to each wanted timestamp instead of reading the whole
                # file: decoding 727 frames of 1080p costs ~13 s per clip, while
                # eight seeks cost a fraction of that.
                cap = min(advertised, max_decode)
                # With ``stream=`` the offset is in that stream's time_base, not
                # AV_TIME_BASE; mixing the two silently seeks to the file start
                # and every "frame" comes back identical.
                tb = float(video_stream.time_base or 0) or (1.0 / 1_000_000)
                for index in _evenly_spaced(cap, frames):
                    target = index / fps
                    try:
                        container.seek(int(target / tb), stream=video_stream)
                    except Exception:
                        try:
                            container.seek(int(target * 1_000_000))
                        except Exception:
                            break
                    grabbed = None
                    for frame in container.decode(video_stream):
                        grabbed = frame
                        stamp = frame.time
                        if stamp is None or stamp >= target - (0.5 / fps):
                            break
                    if grabbed is None:
                        break
                    kept.append(_grab(grabbed))

            if not kept:
                # Unknown length, or seeking unsupported: stream the whole clip
                # but only keep downscaled frames, capped at max_decode.
                every = max(1, max_decode // max(frames * 4, 1))
                for index, frame in enumerate(container.decode(video_stream)):
                    if index >= max_decode:
                        break
                    if index % every == 0:
                        kept.append(_grab(frame))
            if not kept:
                raise RuntimeError(f"no decodable frames in {path}")
            chosen = [kept[i] for i in _evenly_spaced(len(kept), frames)]
            while len(chosen) < frames:
                chosen.append(chosen[-1])
            chosen = chosen[:frames]
            import torch.nn.functional as F
            tensor = torch.from_numpy(np.stack(chosen)).permute(0, 3, 1, 2).float() / 255.0
            if tensor.shape[-1] != size or tensor.shape[-2] != size:
                tensor = F.interpolate(tensor, size=(size, size), mode="bilinear",
                                       align_corners=False)
            rgb = tensor.contiguous()
            del kept, chosen, tensor

        else:
            # audio-only clip: keep a blank frame stack so the batched forward
            # pass does not special-case the shape, and let the video loss be
            # masked out by has_video.
            rgb = torch.zeros(frames, 3, size, size)

        # ---- audio from the same container (may be absent) ----
        waveform = _decode_audio(path, sample_rate, seconds, av_module=av)
        return rgb, waveform
    finally:
        container.close()


def _audio_clip_dict(record, size, sample_rate, seconds):
    """Build the ClipDataset dict for an audio-only record."""
    waveform = _decode_audio(record.path, sample_rate, seconds)
    has_audio = waveform is not None
    audio = (audio_evidence(waveform, sample_rate)[0] if has_audio
             else torch.zeros(5, 64, 1))
    forensic = torch.zeros(1, 6, size, size)
    video_label = -1 if record.video_label is None else record.video_label
    audio_label = -1 if record.audio_label is None else record.audio_label
    known = [v for v in (record.video_label, record.audio_label) if v is not None]
    fused_label = max(known) if known else -1
    return {
        "rgb": torch.zeros(1, 3, size, size),
        "forensic": forensic,
        "audio": audio,
        "video_label": torch.tensor(video_label, dtype=torch.long),
        "audio_label": torch.tensor(audio_label, dtype=torch.long),
        "fused_label": torch.tensor(fused_label, dtype=torch.long),
        "has_video": torch.tensor(False),
        "has_audio": torch.tensor(has_audio),
        "path": record.path,
        "pairing": record.pairing,
    }


def decode_clip_audio_only(path: str | Path, *, size: int = 224,
                           sample_rate: int = 16000, seconds: float = 4.0) -> dict:
    """Decode an audio-only clip into the dict format :class:`ClipDataset` expects.

    Used by :func:`decode_clip` when a clip has no video stream, and available
    for callers that need the same dict shape from a pure-audio file.
    """
    # No container handle is needed here: _decode_audio opens and closes the file
    # itself. (This function previously called ``av.open`` without importing
    # ``av``, so every call raised NameError.)
    waveform = _decode_audio(path, sample_rate, seconds)
    has_audio = waveform is not None
    audio = (audio_evidence(waveform, sample_rate)[0] if has_audio
             else torch.zeros(5, 64, 1))
    forensic = torch.zeros(1, 6, size, size)
    return {
        "rgb": torch.zeros(1, 3, size, size),
        "forensic": forensic,
        "audio": audio,
        "video_label": torch.tensor(-1, dtype=torch.long),
        "audio_label": torch.tensor(-1, dtype=torch.long),
        "fused_label": torch.tensor(-1, dtype=torch.long),
        "has_video": torch.tensor(False),
        "has_audio": torch.tensor(has_audio),
        "path": str(path),
    }


def _decode_audio(path: str | Path, sample_rate: int, seconds: float,
                  av_module=None) -> torch.Tensor | None:
    """Decode and resample the first audio stream, or return ``None``."""
    try:
        import torchaudio
    except Exception:
        torchaudio = None
    if av_module is None:
        import av as _av
        av = _av
    else:
        av = av_module
    try:
        container = av.open(str(path))
    except Exception:
        return None
    try:
        if not container.streams.audio:
            return None
        stream = container.streams.audio[0]
        raw: list[np.ndarray] = []
        for frame in container.decode(stream):
            # AV audio frames can be (channels, samples) or (samples, channels);
            # normalise to a 1-D mono float array in [-1, 1].
            arr = frame.to_ndarray()  # int s32 (or s16) array
            arr = arr.astype(np.float32)
            if arr.ndim == 2:
                ch = int(getattr(stream, "channels", 0) or 0)
                if ch > 1 and arr.shape[0] == ch:
                    arr = arr.mean(axis=0)            # (channels, samples) -> mono
                elif ch > 1 and arr.shape[1] == ch:
                    arr = arr.mean(axis=1)            # (samples, channels) -> mono
                else:
                    arr = arr[0] if arr.shape[0] == 1 else arr[:, 0]
            elif arr.ndim > 2:
                arr = arr.reshape(-1)
            else:
                pass
            raw.append(arr)
        if not raw:
            return None
        samples = np.concatenate(raw)
        waveform = torch.from_numpy(samples).float().unsqueeze(0)
        if torchaudio is not None:
            waveform = torchaudio.functional.resample(
                waveform, orig_freq=int(stream.sample_rate or 16000),
                new_freq=sample_rate)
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
        # Drop records whose media cannot be opened instead of crashing mid-epoch.
        usable = []
        dropped = 0
        for record in records:
            audio_only = (record.video_label is None
                          and record.audio_label is not None)
            if audio_only:
                # audio comes from audio_path (or path); require at least one.
                candidate = record.audio_path or record.path
                if candidate and Path(candidate).is_file():
                    usable.append(record)
                else:
                    dropped += 1
                continue
            if record.path and Path(record.path).is_file():
                usable.append(record)
            else:
                dropped += 1
        if dropped:
            print(f"ClipDataset: dropped {dropped} unusable record(s); "
                  f"kept {len(usable)}", flush=True)
        self.records = usable
        self.frames = frames
        self.image_size = image_size
        self.audio_seconds = audio_seconds
        self.sample_rate = sample_rate

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]

        # Audio-only manifest entries have no video stream. Those used to raise
        # in decode_clip before PyAV gating was relaxed; now decode_clip returns
        # a blank frame stack for them, but we still special-case the shape here
        # so forensic channels are never computed from a blank image and so the
        # returned has_video flag is unambiguous.
        audio_only = (record.video_label is None and record.audio_label is not None)

        if audio_only:
            clip = _audio_clip_dict(record, self.image_size, self.sample_rate,
                                    self.audio_seconds)
            # _audio_clip_dict returns a single-frame audio tensor; the model and
            # collate expect [frames, ...], so replicate across the frame dim.
            clip["rgb"] = clip["rgb"].expand(self.frames, -1, -1, -1)
            clip["forensic"] = clip["forensic"].expand(self.frames, -1, -1, -1)
            return clip

        rgb, waveform = decode_clip(
            record.path, frames=self.frames, size=self.image_size,
            sample_rate=self.sample_rate, seconds=self.audio_seconds,
        )
        if record.audio_path:
            # Synthetic pairing: frames from one file, audio from another. This is
            # the only way the fusion stack ever sees two live streams when the
            # video source ships no audio track at all.
            waveform = load_audio(record.audio_path, self.sample_rate,
                                  self.audio_seconds)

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
            "pairing": record.pairing,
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
        "pairing": [item.get("pairing", "") for item in batch],
    }
