"""Curate DeepSpeak v2 HF rows into Oracle-VA's strict paired-AV manifest.

This adapter intentionally uses only the documented DeepSpeak v2 fields. It
does not infer labels from filenames. The dataset is gated and the user must
complete the authors' access/licensing process before this command can read it.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DATASET_ID = "faridlab/deepspeak_v2"


class DisjointSet:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        self.parent.setdefault(item, item)
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union_all(self, items: list[str]) -> None:
        if not items:
            return
        root = self.find(items[0])
        for item in items[1:]:
            other = self.find(item)
            if root != other:
                self.parent[other] = root


def _field(row: dict[str, Any], *names: str) -> Any:
    for name in names:
        if name in row:
            return row[name]
    return None


def _metadata(row: dict[str, Any], kind: str) -> dict[str, Any]:
    value = _field(row, f"metadata-{kind}", f"metadata_{kind}")
    return value if isinstance(value, dict) else {}


def _identity_and_recording_tokens(row: dict[str, Any]) -> tuple[list[str], list[str]]:
    if str(_field(row, "type") or "").strip().lower() == "real":
        meta = _metadata(row, "real")
        identity = _field(meta, "identity")
        recording = _field(meta, "recording")
        return ([f"identity:{identity}"] if identity is not None else [],
                [f"recording:{recording}"] if recording is not None else [])
    meta = _metadata(row, "fake")
    identities = [_field(meta, "identity-source", "identity_source"),
                  _field(meta, "identity-target", "identity_target")]
    recordings = [_field(meta, "recording-source", "recording_source"),
                  _field(meta, "recording-target", "recording_target")]
    return ([f"identity:{value}" for value in identities if value is not None],
            [f"recording:{value}" for value in recordings if value is not None])


def _normalize(row: dict[str, Any], official_split: str) -> dict[str, Any]:
    kind = str(_field(row, "type") or "").strip().lower()
    if kind not in {"real", "fake"}:
        raise ValueError(f"Unexpected DeepSpeak type={kind!r}; expected real/fake")
    video_value = _field(row, "video-file", "video_file")
    if isinstance(video_value, dict):
        video_value = video_value.get("path")
    if not video_value:
        raise ValueError("DeepSpeak row has no video-file path")
    video_path = Path(str(video_value)).expanduser().resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"DeepSpeak video file is not materialized locally: {video_path}")

    video_label = int(kind == "fake")
    fake_meta = _metadata(row, "fake")
    audio_config = str(_field(fake_meta, "audio-config", "audio_config") or "").strip().lower()
    if kind == "real":
        audio_label = 0
    elif audio_config == "real":
        audio_label = 0
    elif audio_config in {"elevenlabs", "playht", "speechify"}:
        audio_label = 1
    else:
        raise ValueError(f"Cannot determine audio label from metadata-fake.audio-config={audio_config!r}")

    identity_tokens, recording_tokens = _identity_and_recording_tokens(row)
    if not identity_tokens or not recording_tokens:
        raise ValueError("Missing identity/recording metadata needed for leakage-safe splitting")
    generator = (str(_field(fake_meta, "engine") or "real") if kind == "fake" else "real")
    return {
        "video_path": str(video_path),
        # DeepSpeak stores the synchronized audio in the video container.
        "audio_path": str(video_path),
        "video_label": video_label,
        "audio_label": audio_label,
        "joint_label": max(video_label, audio_label),
        "source_group": "|".join(sorted(set(recording_tokens))),
        "identity_group": "|".join(sorted(set(identity_tokens))),
        "generator": generator,
        "split": official_split,
        "audio_offset_sec": 0,
        "_identities": identity_tokens,
        "_recordings": recording_tokens,
    }


def _has_audio_and_video(path: str) -> bool:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe is missing; install ffmpeg before curation")
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "stream=codec_type",
         "-of", "json", path], check=True, capture_output=True, text=True,
    )
    kinds = {stream.get("codec_type") for stream in json.loads(result.stdout).get("streams", [])}
    return {"audio", "video"}.issubset(kinds)


def _stable_validation_group(tokens: list[str], seed: int) -> int:
    value = "|".join(sorted(tokens)).encode("utf-8")
    digest = hashlib.sha256(str(seed).encode("ascii") + b":" + value).digest()
    return int.from_bytes(digest[:8], "big") % 100


def _assign_validation(rows: list[dict[str, Any]], seed: int, fraction: float) -> None:
    dsu = DisjointSet()
    for row in rows:
        # Keep every linked identity and source recording together. This avoids
        # putting a face-swap variant in validation while its source is in train.
        dsu.union_all(row["_identities"] + row["_recordings"])
    components: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        members = row["_identities"] + row["_recordings"]
        roots = {dsu.find(token) for token in members}
        if len(roots) != 1:
            raise RuntimeError("Internal group-linking failure while preparing split")
        components[next(iter(roots))].append(row)

    target = int(round(fraction * 100))
    for cutoff in range(max(1, target - 5), min(90, target + 6)):
        for component, members in components.items():
            destination = ("validation" if _stable_validation_group(
                [component], seed
            ) < cutoff else "train")
            for row in members:
                row["split"] = destination
        by_split = {name: [row for row in rows if row["split"] == name]
                    for name in ("train", "validation")}
        if all(by_split[name] for name in by_split) and all(
            {row[key] for row in by_split[name]} == {0, 1}
            for name in by_split for key in ("video_label", "audio_label", "joint_label")
        ):
            return
    raise RuntimeError(
        "Could not make a grouped validation split with both labels for all heads. "
        "No manifest was written; inspect dataset metadata/group structure."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DATASET_ID)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--limit-per-label-pair", type=int, default=128,
                        help="Pilot cap per observed (video_label,audio_label,split) combination; 0 keeps all rows")
    parser.add_argument("--shuffle-buffer", type=int, default=10000)
    parser.add_argument("--max-scan-per-split", type=int, default=50000,
                        help="Bound the streaming pilot scan; 0 scans the full official split")
    parser.add_argument("--preflight-only", action="store_true",
                        help="Check access, documented fields, and one AV container per split; do not write a manifest")
    parser.add_argument("--max-rejected", type=int, default=0,
                        help="Maximum rows with missing/bad AV data to skip; default fails on the first")
    args = parser.parse_args()
    if not 0.05 <= args.validation_fraction <= 0.4:
        parser.error("validation-fraction must be between 0.05 and 0.4")
    if args.limit_per_label_pair < 0 or args.max_rejected < 0 or args.max_scan_per_split < 0:
        parser.error("limits cannot be negative")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install the pinned HF extra first: pip install -e '.[hf]'") from exc

    token = os.environ.get("HF_TOKEN")
    print(f"[DeepSpeak] loading {args.dataset}; authenticated={bool(token)}", flush=True)
    print("[DeepSpeak] access requires the authors' request form and accepted HF terms. "
          "This command does not bypass either gate.", flush=True)
    dataset = load_dataset(args.dataset, trust_remote_code=True, token=token, streaming=True)
    if not hasattr(dataset, "keys") or not {"train", "test"}.issubset(set(dataset.keys())):
        raise RuntimeError(f"Expected official train/test splits; got {list(dataset.keys()) if hasattr(dataset, 'keys') else type(dataset)}")

    if args.preflight_only:
        for split_name in ("train", "test"):
            first = next(iter(dataset[split_name]), None)
            if first is None:
                raise RuntimeError(f"DeepSpeak official {split_name} split is empty")
            row = _normalize(dict(first), split_name)
            if not _has_audio_and_video(row["video_path"]):
                raise RuntimeError(f"Preflight {split_name}: container has no paired audio/video streams")
            print(f"[DeepSpeak preflight] {split_name}: fields and AV decode OK; "
                  f"video_label={row['video_label']} audio_label={row['audio_label']} "
                  f"engine={row['generator']}", flush=True)
        print("PREFLIGHT READY: access and one row per official split verified. "
              "This does not validate the full data or start training.", flush=True)
        return

    normalized: dict[str, list[dict[str, Any]]] = {"train": [], "test": []}
    rejected: Counter[str] = Counter()
    for split_name in ("train", "test"):
        source = dataset[split_name]
        if hasattr(source, "shuffle"):
            source = source.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)
        print(f"[DeepSpeak] scanning official {split_name} split", flush=True)
        selected_pairs: Counter[tuple[int, int]] = Counter()
        selected_heads: Counter[tuple[str, int]] = Counter()
        for index, raw in enumerate(source):
            try:
                row = _normalize(dict(raw), split_name)
                pair = (row["video_label"], row["audio_label"])
                if args.limit_per_label_pair and selected_pairs[pair] >= args.limit_per_label_pair:
                    continue
                if not _has_audio_and_video(row["video_path"]):
                    raise ValueError("container is missing an audio or video stream")
                normalized[split_name].append(row)
                selected_pairs[pair] += 1
                for head in ("video", "audio", "joint"):
                    selected_heads[(head, row[f"{head}_label"])] += 1
            except Exception as exc:
                rejected[type(exc).__name__ + ": " + str(exc)] += 1
                if sum(rejected.values()) > args.max_rejected:
                    raise RuntimeError(
                        f"Curation stopped at source row {index}: {exc}. "
                        "No manifest was written. Increase --max-rejected only after reviewing the failure."
                    ) from exc
            if (index + 1) % 1000 == 0:
                print(f"[DeepSpeak] {split_name} scanned={index + 1:,} "
                      f"usable={len(normalized[split_name]):,} pairs={dict(selected_pairs)}", flush=True)
            enough = (args.limit_per_label_pair > 0 and all(
                selected_heads[(head, label)] >= args.limit_per_label_pair
                for head in ("video", "audio", "joint") for label in (0, 1)
            ))
            scan_limit = (args.max_scan_per_split > 0 and index + 1 >= args.max_scan_per_split)
            if enough or scan_limit:
                break

    _assign_validation(normalized["train"], args.seed, args.validation_fraction)
    rows = normalized["train"] + normalized["test"]
    if args.limit_per_label_pair:
        random.Random(args.seed).shuffle(rows)
        counts: Counter[tuple[str, int, int]] = Counter()
        limited = []
        for row in rows:
            key = (row["split"], row["video_label"], row["audio_label"])
            if counts[key] < args.limit_per_label_pair:
                counts[key] += 1
                limited.append(row)
        rows = limited

    manifest_path = args.output_dir / "av_manifest.csv"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fields = ["video_path", "audio_path", "video_label", "audio_label", "joint_label",
              "source_group", "identity_group", "generator", "split", "audio_offset_sec"]
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in rows)

    # Import after writing so failures leave an inspectable candidate manifest;
    # READY is printed only if every strict trainer check succeeds.
    from .data import read_manifest
    validated = read_manifest(manifest_path)
    counts = {split: {
        "rows": sum(row["split"] == split for row in validated),
        "video_real": sum(row["split"] == split and row["video_label"] == 0 for row in validated),
        "video_fake": sum(row["split"] == split and row["video_label"] == 1 for row in validated),
        "audio_real": sum(row["split"] == split and row["audio_label"] == 0 for row in validated),
        "audio_fake": sum(row["split"] == split and row["audio_label"] == 1 for row in validated),
    } for split in ("train", "validation", "test")}
    report = {
        "dataset": args.dataset,
        "official_test_preserved": True,
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "limit_per_label_pair": args.limit_per_label_pair or None,
        "max_scan_per_split": args.max_scan_per_split or None,
        "rows": counts,
        "rejected_rows": dict(rejected),
        "manifest": str(manifest_path.resolve()),
        "note": "DeepSpeak audio is decoded from each video container. Review the dataset license and curation counts before training.",
    }
    report_path = args.output_dir / "curation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print("READY: strict manifest validation passed. Review the report before training.", flush=True)


if __name__ == "__main__":
    main()
