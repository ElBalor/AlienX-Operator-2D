"""Materialise the mixed fine-tune library from Hugging Face and local folders.

The builder answers one question: what exactly will the checkpoint be adapted
on? It reads the source registry, streams images from each Hub repository (or
walks a local folder), de-duplicates by byte hash *and* perceptual hash, assigns
every disjointness key to exactly one split, caps the per-bucket budget, adds
hard negatives derived from real images, and writes manifests.

The output is a plain image library plus CSV manifests, so the fine-tune runs
offline and a reviewer can inspect every row that produced a number.

Example (small, laptop-sized):

    python finetune/build_mixture.py \
      --config finetune/sources.json \
      --out data/mixture \
      --max-per-bucket-class train=800,val=200,test=200 \
      --limit-scale 0.1
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

if __package__ in (None, ""):  # Allow `python finetune/build_mixture.py`.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finetune import BUCKETS, zip_source
from finetune.config import SPLITS, folder_group, load_config, split_for_key
from finetune.hard_negatives import VARIANTS, hard_negative_variants, save_variant

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
MANIFEST_FIELDS = ["path", "label", "bucket", "group", "source", "variant", "split", "weight"]


@dataclass
class Row:
    path: str
    label: int
    bucket: str
    group: str
    source: str
    variant: str
    forced: str = "auto"
    split: str = ""
    weight: float = 1.0
    digest: str = ""
    thumb: bytes = b""
    from_folder: bool = field(default=False)


def _pil_from_hub(value) -> Image.Image:
    """Decode a Hub image cell, whether it arrives as PIL, bytes or a path."""
    if isinstance(value, Image.Image):
        image = value
    elif isinstance(value, dict):
        if value.get("bytes") is not None:
            image = Image.open(io.BytesIO(value["bytes"]))
        elif value.get("path"):
            image = Image.open(value["path"])
        else:
            raise ValueError("Hub image cell has neither bytes nor path")
    elif isinstance(value, (bytes, bytearray)):
        image = Image.open(io.BytesIO(value))
    else:
        raise TypeError(f"Unsupported Hub image value: {type(value).__name__}")
    return image.convert("RGB")


def _fingerprint(image: Image.Image) -> bytes:
    """32x32 grayscale thumbnail used for the near-duplicate check."""
    gray = image.convert("L").resize((32, 32), Image.Resampling.BILINEAR)
    return np.asarray(gray, dtype=np.uint8).tobytes()


def _coarse_key(thumb: bytes) -> int:
    """16-bit 4x4 block signature: a cheap candidate index for near-duplicates."""
    grid = np.frombuffer(thumb, dtype=np.uint8).reshape(32, 32).astype(np.float32)
    blocks = grid.reshape(4, 8, 4, 8).mean(axis=(1, 3)).flatten()
    bits = 0
    for value in blocks:
        bits = (bits << 1) | int(value > blocks.mean())
    return bits


def _prepare(image: Image.Image, max_side: int) -> Image.Image:
    """Shrink to fit the working resolution, preserving aspect ratio."""
    width, height = image.size
    longest = max(width, height)
    if longest <= max_side:
        return image
    scale = max_side / longest
    return image.resize((max(8, round(width * scale)), max(8, round(height * scale))),
                        Image.Resampling.BICUBIC)


def _save(image: Image.Image, destination: Path) -> tuple[str, bytes]:
    """Save losslessly (PNG) so forensic detail is not altered by the builder."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, format="PNG", optimize=False)
    digest = hashlib.sha1(destination.read_bytes()).hexdigest()
    return digest, _fingerprint(image)


def _iter_hf_rows(source: dict, seed: int, take_limit: int, shuffle_buffer: int, token):
    from datasets import load_dataset

    stream = load_dataset(source["dataset"], name=source.get("config"),
                          split=source.get("split", "train"), streaming=True, token=token)
    required = {source["image_column"], source["label_column"]}
    if source.get("key_column"):
        required.add(source["key_column"])
    missing = required - set(stream.column_names)
    if missing:
        raise ValueError(f"{source['name']}: split {source.get('split')!r} is missing columns "
                         f"{sorted(missing)}; available: {sorted(stream.column_names)}")
    stream = stream.decode(False)
    buffer = max(512, min(shuffle_buffer, take_limit or shuffle_buffer))
    # Deliberately no .take() here. Several corpora store their classes in
    # contiguous blocks (FF++ writes its real frames before the first fake
    # one), so a truncated stream can hand back a single class and no amount
    # of shuffling a 4096-row buffer reaches the other side. collect_hf walks
    # until both quotas are met and stops at a streamed-row safety cap.
    return stream.shuffle(seed=seed, buffer_size=buffer)


def _limit_for(source: dict, spec: dict, raw: str, split: str, limit_scale: float) -> int:
    """Effective per-label limit for the active split.

    The labels map carries a default cap (``spec['limit']``). The source-level
    ``caps`` dict, when present, overrides that per split so a source whose
    classes arrive in blocks can keep streaming past the first one.
    """
    default = int(spec.get("limit", 5000))
    raw_limit = default
    if source.get("caps"):
        raw_limit = source["caps"].get(split, raw_limit)
    if raw_limit is None or raw_limit <= 0:
        raw_limit = default
    return max(1, int(round(int(raw_limit) * limit_scale)))


def collect_hf(source: dict, config: dict, out_root: Path, max_side: int,
               shuffle_buffer: int, token, limit_scale: float, verbose: bool) -> list[Row]:
    seed = int(config.get("seed", 42))
    entries = {str(raw): spec for raw, spec in source["labels"].items()}
    default_limit = 5000
    limits: dict[str, int] = {}
    for raw, spec in entries.items():
        limit = spec.get("limit")
        if limit is None:
            print(f"  [{source['name']}] label {raw!r} has no limit; defaulting to "
                  f"{default_limit} rows so the builder never streams a whole corpus by accident",
                  flush=True)
            limit = default_limit
        limits[raw] = max(1, int(round(int(limit) * limit_scale)))
    take_limit = sum(limits.values())
    max_streamed = take_limit * 12 if take_limit else None
    split = source.get("split", "train")
    rows: list[Row] = []
    seen_counts: dict[str, int] = {raw: 0 for raw in entries}
    skipped: dict[str, int] = {}
    source_dir = out_root / "library" / source["name"]
    started = time.time()
    for index, raw_row in enumerate(_iter_hf_rows(source, seed, take_limit, shuffle_buffer, token), start=1):
        if max_streamed and index > max_streamed:
            print(f"  [{source['name']}] stopped after {index - 1:,} streamed rows "
                  f"without filling every label quota: {dict(seen_counts)}", flush=True)
            break
        raw_label = str(raw_row[source["label_column"]])
        # A "*" entry maps every value of the label column, which is how a
        # column like artbench's `artist` becomes a group key instead of a class.
        if "*" in entries:
            raw_label, spec = "*", entries["*"]
        else:
            spec = entries.get(raw_label)
        if spec is None:
            # Unmapped labels (a third class, a "reference" split, a caption
            # column variant) are skipped and counted, never guessed.
            skipped[raw_label] = skipped.get(raw_label, 0) + 1
            continue
        if seen_counts.get(raw_label, 0) >= limits.get(raw_label, 1):
            continue
        image = _prepare(_pil_from_hub(raw_row[source["image_column"]]), max_side)
        destination = source_dir / f"{hashlib.sha1(image.tobytes()).hexdigest()[:20]}.png"
        digest, thumb = _save(image, destination)
        if spec.get("unique"):
            key_value = digest[:16]
        elif source.get("key_column"):
            key_value = str(raw_row[source["key_column"]])
        else:
            key_value = str(spec.get("key", source["name"]))
        group = f"{source['name']}:{key_value}"
        rows.append(Row(path=destination.relative_to(out_root).as_posix(),
                        label=1 if spec["label"] == "fake" else 0,
                        bucket=spec["bucket"], group=group, source=source["name"],
                        variant="source", forced=spec.get("split", "auto"),
                        digest=digest, thumb=thumb))
        seen_counts[raw_label] = seen_counts.get(raw_label, 0) + 1
        if verbose and index % 250 == 0:
            print(f"  [{source['name']}] streamed={index:,} kept={len(rows):,} "
                  f"({time.time() - started:.0f}s)", flush=True)
        # Recompute the active split's per-label limits each time we keep a row.
        if source.get("caps"):
            split_caps = source["caps"].get(split)
            if isinstance(split_caps, dict):
                for raw, spec in entries.items():
                    entry_limit = split_caps.get(raw)
                    if entry_limit is None:
                        entry_limit = _limit_for(source, spec, raw, split, limit_scale)
                    entry_limit = int(entry_limit)
                    if entry_limit > limits.get(raw, 1):
                        limits[raw] = entry_limit
                        take_limit = sum(limits.values())
                        max_streamed = take_limit * 12
            else:
                for raw, spec in entries.items():
                    entry_limit = _limit_for(source, spec, raw, split, limit_scale)
                    if entry_limit > limits.get(raw, 1):
                        limits[raw] = entry_limit
                        take_limit = sum(limits.values())
                        max_streamed = take_limit * 12
        if take_limit and all(seen_counts.get(raw, 0) >= limits.get(raw, 1) for raw in entries):
            break
    if skipped:
        print(f"  [{source['name']}] skipped unmapped labels: "
              + ", ".join(f"{name}={count}" for name, count in sorted(skipped.items())), flush=True)
    summary = ", ".join(f"{raw}:{seen_counts.get(raw, 0):,}" for raw in sorted(entries))
    print(f"  [{source['name']}] kept {len(rows):,} images in {time.time() - started:.0f}s "
          f"({summary})", flush=True)
    empty = [raw for raw, limit in limits.items() if limit and not seen_counts.get(raw)]
    if empty:
        print(f"  [{source['name']}] WARNING: no rows for label(s) {empty}; "
              f"the stream ended before those classes appeared", flush=True)
    return rows


def _folder_labels(source: dict, root: Path) -> dict[Path, str]:
    """Map every image under a folder to real or fake.

    With no label file the folder tree carries the label: a path part named
    ``fake``/``ai``/``synthetic`` (or ``real``/``human``) decides the class.
    A CSV/JSONL label file may be supplied instead with path,label columns.
    """
    extensions = tuple(source.get("extensions", IMAGE_SUFFIXES))
    images = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in extensions)
    label_file = source.get("label_file")
    if label_file:
        mapping: dict[str, str] = {}
        path = Path(label_file)
        if not path.is_absolute():
            path = root / path
        text = path.read_text(encoding="utf-8-sig")
        if path.suffix.lower() == ".jsonl":
            for line in text.splitlines():
                if line.strip():
                    record = json.loads(line)
                    mapping[record["path"]] = record["label"]
        else:
            for record in csv.DictReader(io.StringIO(text)):
                mapping[record["path"]] = record["label"]
        resolved: dict[Path, str] = {}
        for image in images:
            key = image.relative_to(root).as_posix()
            label = mapping.get(key) or mapping.get(image.name)
            if not label:
                raise ValueError(f"{source['name']}: no label for {key} in {path.name}")
            resolved[image] = label
        return resolved
    default = source["label"]
    resolved = {}
    for image in images:
        parts = {part.lower() for part in image.relative_to(root).parts[:-1]}
        if parts & {"fake", "ai", "synthetic", "generated"}:
            resolved[image] = "fake"
        elif parts & {"real", "human", "authentic"}:
            resolved[image] = "real"
        else:
            resolved[image] = default
    return resolved


def collect_folder(source: dict, config: dict, out_root: Path, max_side: int,
                   limit_scale: float, verbose: bool) -> list[Row]:
    root = Path(source["root"]).expanduser()
    if not root.is_dir():
        if source.get("on_error", "warn") == "fail":
            raise FileNotFoundError(f"{source['name']}: folder not found: {root}")
        print(f"  [{source['name']}] SKIPPED: folder not found: {root}", flush=True)
        return []
    labelled = _folder_labels(source, root)
    items = sorted(labelled.items())
    limit = source.get("limit")
    limit = max(1, int(round(int(limit) * limit_scale))) if limit else None
    if limit and len(items) > limit:
        # Sample instead of taking the alphabetically first files, which would
        # bias the mixture toward one naming prefix.
        items = random.Random(int(config.get("seed", 42))).sample(items, limit)
    rows: list[Row] = []
    for index, (image_path, label) in enumerate(items, start=1):
        try:
            with Image.open(image_path) as opened:
                image = _prepare(opened.convert("RGB"), max_side)
        except Exception as exc:  # A single unreadable file must not kill a 30k build.
            print(f"  [{source['name']}] skip unreadable {image_path.name}: {exc}", flush=True)
            continue
        group = folder_group(source, image_path)
        destination = out_root / "library" / source["name"] / f"{hashlib.sha1(image.tobytes()).hexdigest()[:20]}.png"
        digest, thumb = _save(image, destination)
        rows.append(Row(path=destination.relative_to(out_root).as_posix(),
                        label=1 if label == "fake" else 0, bucket=source["bucket"],
                        group=group, source=source["name"], variant="source",
                        forced=source.get("split_policy", "auto"),
                        digest=digest, thumb=thumb, from_folder=True))
        if verbose and index % 250 == 0:
            print(f"  [{source['name']}] scanned={index:,} kept={len(rows):,}", flush=True)
    print(f"  [{source['name']}] kept {len(rows):,} images", flush=True)
    return rows


def _zip_row(source: dict, spec: dict, out_root: Path, source_dir: Path,
             image: Image.Image, key: str, max_side: int) -> Row:
    """Store one decoded archive image as a manifest row."""
    image = _prepare(image, max_side)
    destination = source_dir / f"{hashlib.sha1(image.tobytes()).hexdigest()[:20]}.png"
    digest, thumb = _save(image, destination)
    return Row(path=destination.relative_to(out_root).as_posix(),
               label=1 if spec["label"] == "fake" else 0,
               bucket=spec["bucket"],
               group=f"{source['name']}:{digest[:16] if spec.get('unique') else key}",
               source=source["name"], variant="source",
               forced=spec.get("split", "auto"), digest=digest, thumb=thumb)


def collect_zip(source: dict, config: dict, out_root: Path, max_side: int,
                limit_scale: float, verbose: bool, token=None) -> list[Row]:
    """Collect from a zip archive published inside a Hub dataset repository.

    Used for corpora that ship one giant archive and a JSON manifest instead of
    parquet shards (SuSy). The archive is read over HTTP range requests, so a
    15 GB zip costs only the members actually sampled. Two packaging styles
    inside the same archive are both handled: parquet members that store image
    bytes (rows are sampled exactly, no full decode) and loose image members.
    """
    rng = random.Random(int(config.get("seed", 42)) + 11)
    entries = source["labels"]
    source_dir = out_root / "library" / source["name"]
    revision = source.get("revision", "main")
    rows: list[Row] = []
    started = time.time()
    for archive_name, archive_path in source["files"].items():
        url = zip_source.resolve_archive_url(source["dataset"], archive_path, revision)
        print(f"  [{source['name']}] opening {archive_path} for split {archive_name!r}", flush=True)
        try:
            archive = zip_source.open_archive(url, token=token)
        except Exception as exc:
            raise RuntimeError(f"cannot open {url}: {exc}") from exc
        grouped: dict[str, list[str]] = {}
        for name in zip_source.file_members(archive):
            grouped.setdefault(zip_source.member_class(name), []).append(name)
        with tempfile.TemporaryDirectory(prefix=f"oracle-{source['name']}-") as work:
            for class_name, spec in entries.items():
                limit = spec.get("limit")
                limit = max(1, int(round(int(limit) * limit_scale))) if limit else None
                names = sorted(grouped.get(class_name, []))
                if not names:
                    print(f"  [{source['name']}] WARNING: no members for class "
                          f"{class_name!r}; archive has {sorted(grouped)}", flush=True)
                    continue
                packed = [name for name in names if name.lower().endswith(".parquet")]
                loose = ([] if packed else
                         [name for name in names
                          if name.lower().endswith(IMAGE_SUFFIXES)])
                key = spec.get("key", class_name)
                kept = 0
                for name in packed:
                    # Some classes are packaged twice (parquet *and* loose
                    # files); reading the parquet once avoids duplicates.
                    path = zip_source.download_member(archive, name, Path(work), progress=verbose)
                    total = zip_source.parquet_row_count(path)
                    for index, payload in zip_source.parquet_images(
                            path, zip_source.sample_indices(total, limit or total, rng),
                            source.get("image_column")):
                        try:
                            image = zip_source.decode(payload)
                        except Exception as exc:
                            print(f"  [{source['name']}] skip {Path(name).name}#{index}: {exc}",
                                  flush=True)
                            continue
                        rows.append(_zip_row(source, spec, out_root, source_dir, image,
                                             key, max_side))
                        kept += 1
                    path.unlink(missing_ok=True)
                for name in sorted(rng.sample(loose, min(limit or len(loose), len(loose)))):
                    try:
                        image = zip_source.decode(zip_source.read_member(archive, name))
                    except Exception as exc:
                        print(f"  [{source['name']}] skip {name}: {exc}", flush=True)
                        continue
                    rows.append(_zip_row(source, spec, out_root, source_dir, image,
                                         key, max_side))
                    kept += 1
                if verbose:
                    print(f"  [{source['name']}] {class_name}: {kept:,} images", flush=True)
                if limit and not kept:
                    print(f"  [{source['name']}] WARNING: class {class_name!r} produced no "
                          f"images; check the member layout", flush=True)
        archive.close()
    print(f"  [{source['name']}] kept {len(rows):,} images in {time.time() - started:.0f}s",
          flush=True)
    return rows



def dedupe(rows: list[Row], out_root: Path, threshold: float = 1.0,
           enabled: bool = True) -> tuple[list[Row], dict]:
    """Drop byte-identical and perceptually identical images before splitting.

    Cross-source duplicates (the same COCO photograph in two AI-vs-real sets,
    for example) are the quietest form of train/test leakage, so they are
    removed before any split is written. The perceptual test is deliberately
    conservative: a 4x4 block signature narrows the candidates, then the 32x32
    thumbnails must differ by no more than ``threshold`` mean grey levels.
    """
    seen_digest: dict[str, Row] = {}
    seen_signature: dict[int, list[Row]] = {}
    kept: list[Row] = []
    exact = perceptual = 0
    if not enabled:
        return rows, {"input": len(rows), "kept": len(rows), "dropped": 0,
                      "exact_dropped": 0, "perceptual_dropped": 0}

    def is_near_duplicate(row: Row) -> bool:
        candidate = np.frombuffer(row.thumb, dtype=np.uint8).astype(np.int16)
        for other in seen_signature.get(_coarse_key(row.thumb), []):
            reference = np.frombuffer(other.thumb, dtype=np.uint8).astype(np.int16)
            if np.abs(candidate - reference).mean() <= threshold:
                return True
        return False

    dropped: list[Row] = []
    for row in rows:
        if row.digest in seen_digest:
            exact += 1
        elif is_near_duplicate(row):
            perceptual += 1
        else:
            seen_digest[row.digest] = row
            seen_signature.setdefault(_coarse_key(row.thumb), []).append(row)
            kept.append(row)
            continue
        dropped.append(row)
    # Two rows can share a stored file: the filename is a hash of the prepared
    # pixel bytes, so identical images from different sources land on the same
    # path. Deleting a dropped row's file would then break the kept row that
    # still points at it, so a path is only removed when nothing kept uses it.
    kept_paths = {row.path for row in kept}
    for row in dropped:
        if row.path not in kept_paths:
            Path(out_root, row.path).unlink(missing_ok=True)
    return kept, {"input": len(rows), "kept": len(kept),
                  "dropped": len(rows) - len(kept), "exact_dropped": exact,
                  "perceptual_dropped": perceptual}


def cap_budget(rows: list[Row], caps: dict[str, int], seed: int) -> tuple[list[Row], dict]:
    """Cap the number of images per (split, bucket, label) to hold the budget."""
    if not caps:
        return rows, {}
    rng = random.Random(seed)
    groups: dict[tuple[str, str, int], list[Row]] = {}
    for row in rows:
        groups.setdefault((row.split, row.bucket, row.label), []).append(row)
    kept: list[Row] = []
    removed: dict[str, int] = {}
    for (split, bucket, label), bucket_rows in groups.items():
        cap = caps.get(split)
        if cap and len(bucket_rows) > cap:
            rng.shuffle(bucket_rows)
            removed[f"{split}/{bucket}/{'fake' if label else 'real'}"] = len(bucket_rows) - cap
            bucket_rows = bucket_rows[:cap]
        kept.extend(bucket_rows)
    return sorted(kept, key=lambda row: (row.split, row.bucket, row.label, row.path)), removed


def resolve_splits(rows: list[Row], ratios: dict) -> tuple[list[Row], list[str]]:
    """Assign one split per disjointness group, after every source is collected.

    A single group (one video, one artist, one generator) must never straddle
    two partitions, even when two label entries disagree about a forced split.
    The first assignment wins and the disagreement is reported.
    """
    assigned: dict[str, str] = {}
    conflicts: list[str] = []
    for row in rows:
        if row.group in assigned:
            row.split = assigned[row.group]
            if row.forced != "auto" and row.forced != row.split:
                conflicts.append(f"group {row.group!r} forced to {row.forced!r} "
                                 f"but already assigned to {row.split!r}")
        else:
            row.split = split_for_key(row.group, ratios, forced=row.forced)
            assigned[row.group] = row.split
    return rows, conflicts


def add_hard_negatives(rows: list[Row], out_root: Path, max_per_bucket: int, seed: int,
                       variants: tuple[str, ...], weight: float) -> list[Row]:
    if not max_per_bucket or not variants:
        return []
    rng = random.Random(seed + 7)
    real_rows = [row for row in rows if row.label == 0 and row.bucket != "edited_photoshop"]
    by_bucket: dict[str, list[Row]] = {}
    for row in real_rows:
        by_bucket.setdefault(row.bucket, []).append(row)
    produced: list[Row] = []
    for bucket, bucket_rows in sorted(by_bucket.items()):
        rng.shuffle(bucket_rows)
        for row in bucket_rows[:max_per_bucket]:
            source_path = Path(out_root, row.path)
            try:
                with Image.open(source_path) as opened:
                    image = opened.convert("RGB")
            except Exception as exc:
                print(f"  [hard-negatives] skip {row.path}: {exc}", flush=True)
                continue
            variant_seed = int(row.digest[:8], 16)
            for variant, transformed in hard_negative_variants(image, seed=variant_seed,
                                                              variants=variants):
                suffix = ".jpg" if variant in {"jpeg_heavy", "screenshot", "web_resize"} else ".png"
                destination = (out_root / "library" / "hard_negatives" /
                               f"{row.digest[:12]}_{variant}{suffix}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                save_variant(transformed, variant, destination)
                produced.append(Row(path=destination.relative_to(out_root).as_posix(),
                                    label=0, bucket=bucket, group=row.group,
                                    source=f"{row.source}+hard_negative", variant=variant,
                                    split=row.split, weight=weight))
    print(f"  [hard-negatives] produced {len(produced):,} derived real images", flush=True)
    return produced


def write_manifests(rows: list[Row], out_root: Path) -> dict:
    out_root.mkdir(parents=True, exist_ok=True)
    per_split: dict[str, list[Row]] = {split: [] for split in SPLITS}
    for row in rows:
        per_split[row.split].append(row)
    for split, split_rows in per_split.items():
        with (out_root / f"{split}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            for row in split_rows:
                writer.writerow({key: getattr(row, key) for key in MANIFEST_FIELDS})
    with (out_root / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: getattr(row, key) for key in MANIFEST_FIELDS})
    return per_split


def composition(rows: list[Row], per_split: dict[str, list[Row]]) -> dict:
    report: dict = {"total": len(rows), "splits": {}}
    for split, split_rows in per_split.items():
        buckets: dict[str, dict[str, int]] = {}
        for row in split_rows:
            entry = buckets.setdefault(row.bucket, {"real": 0, "fake": 0, "variants": {}})
            entry["real" if row.label == 0 else "fake"] += 1
            entry["variants"][row.variant] = entry["variants"].get(row.variant, 0) + 1
        report["splits"][split] = {
            "total": len(split_rows),
            "real": sum(1 for row in split_rows if row.label == 0),
            "fake": sum(1 for row in split_rows if row.label == 1),
            "buckets": buckets,
        }
    report["groups"] = {}
    for row in rows:
        entry = report["groups"].setdefault(row.group, {"split": row.split, "n": 0})
        entry["n"] += 1
    leaked = {key: entry["split"] for key, entry in report["groups"].items()}
    report["group_count"] = len(leaked)
    report["sources"] = sorted({row.source for row in rows})
    report["buckets_expected"] = list(BUCKETS)
    print("\nComposition")
    print(f"{'split':<6}{'total':>8}{'real':>8}{'fake':>8}  buckets")
    for split, info in report["splits"].items():
        buckets = ", ".join(f"{name}={entry['real'] + entry['fake']}"
                            for name, entry in sorted(info["buckets"].items()))
        print(f"{split:<6}{info['total']:>8}{info['real']:>8}{info['fake']:>8}  {buckets}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("finetune/sources.json"))
    parser.add_argument("--out", type=Path, default=Path("data/mixture"))
    parser.add_argument("--max-side", type=int, default=512,
                        help="Longest side of stored images (lossless PNG)")
    parser.add_argument("--max-per-bucket-class", default="train=2500,val=600,test=600",
                        help="Cap per split as split=count pairs, or 'none'")
    parser.add_argument("--hard-negative-buckets", type=int, default=250,
                        help="Real images per bucket converted into hard negatives, or 0 to skip")
    parser.add_argument("--hard-negative-variants", default=",".join(VARIANTS))
    parser.add_argument("--hard-negative-weight", type=float, default=0.5,
                        help="Sampling weight of derived hard negatives relative to source rows")
    parser.add_argument("--shuffle-buffer", type=int, default=4096)
    parser.add_argument("--limit-scale", type=float, default=1.0,
                        help="Scale every source limit; use a small value for a smoke build")
    parser.add_argument("--token", default=None, help="HF token; prefer `hf auth login` or HF_TOKEN")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dedupe-threshold", type=float, default=1.0,
                        help="Mean grey-level difference on 32x32 thumbnails counted as a duplicate")
    parser.add_argument("--no-dedupe", action="store_true")
    parser.add_argument("--only", default=None,
                        help="Comma-separated source names to build (default: every enabled source)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if args.limit_scale <= 0:
        parser.error("--limit-scale must be positive")
    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    caps: dict[str, int] = {}
    if args.max_per_bucket_class.strip().lower() not in {"none", ""}:
        for part in args.max_per_bucket_class.split(","):
            split, _, value = part.partition("=")
            if split.strip() not in SPLITS or not value.strip().isdigit():
                parser.error(f"--max-per-bucket-class expects train=N,val=N,test=N; got {part!r}")
            caps[split.strip()] = int(value)
    variants = tuple(v.strip() for v in args.hard_negative_variants.split(",") if v.strip())
    out_root = args.out
    out_root.mkdir(parents=True, exist_ok=True)

    rows: list[Row] = []
    warnings: list[str] = []
    only = {name.strip() for name in args.only.split(",")} if args.only else None
    if only:
        known = {source["name"] for source in config["sources"]}
        unknown = only - known
        if unknown:
            parser.error(f"--only names unknown sources: {sorted(unknown)}")
    for source in config["sources"]:
        if source.get("enabled", True) is False:
            print(f"  [{source['name']}] disabled in config", flush=True)
            continue
        if only and source["name"] not in only:
            continue
        print(f"-> {source['name']} ({source['kind']})", flush=True)
        try:
            if source["kind"] == "hf":
                rows.extend(collect_hf(source, config, out_root, args.max_side,
                                       args.shuffle_buffer, args.token, args.limit_scale,
                                       verbose=not args.quiet))
            elif source["kind"] == "zip":
                rows.extend(collect_zip(source, config, out_root, args.max_side,
                                        args.limit_scale, verbose=not args.quiet,
                                        token=args.token))
            else:
                rows.extend(collect_folder(source, config, out_root, args.max_side,
                                           args.limit_scale, verbose=not args.quiet))
        except Exception as exc:
            message = f"{source['name']}: {type(exc).__name__}: {exc}"
            if source.get("on_error", "warn") == "fail":
                raise
            warnings.append(message)
            print(f"  [{source['name']}] FAILED (continuing): {message}", flush=True)
    if not rows:
        raise SystemExit("No images were collected. Check the source config, limits and access.")

    print("-> de-duplicating", flush=True)
    rows, dedupe_report = dedupe(rows, out_root, threshold=args.dedupe_threshold,
                                 enabled=not args.no_dedupe)
    rows, split_conflicts = resolve_splits(rows, config["ratios"])
    warnings.extend(split_conflicts[:5])
    rows, removed = cap_budget(rows, caps, int(config["seed"]))
    derived = add_hard_negatives(rows, out_root, args.hard_negative_buckets,
                                 int(config["seed"]), variants, args.hard_negative_weight)
    rows = sorted(rows + derived, key=lambda row: (row.split, row.bucket, row.label, row.path))
    per_split = write_manifests(rows, out_root)
    report = composition(rows, per_split)
    report["dedupe"] = dedupe_report
    report["capped"] = removed
    report["hard_negatives"] = len(derived)
    report["hard_negative_variants"] = list(variants)
    report["source_warnings"] = warnings
    report["config"] = str(args.config)
    report["ratio_target"] = config["ratios"]
    (out_root / "mixture_report.json").write_text(json.dumps(report, indent=2, sort_keys=True),
                                                  encoding="utf-8")
    for split, split_rows in per_split.items():
        if not split_rows:
            continue
        labels = {row.label for row in split_rows}
        if len(labels) != 2:
            warnings.append(f"{split} contains only one class; the split is unusable")
        if len(split_rows) < 100:
            warnings.append(f"{split} is very small ({len(split_rows)} images)")
    missing = sorted(set(BUCKETS) - {row.bucket for row in rows if row.split == "test"})
    if missing:
        warnings.append(f"test split has no images for buckets: {missing}")
    print(f"\nLibrary: {out_root.resolve()}")
    print(f"Manifests: train.csv / val.csv / test.csv")
    for split in SPLITS:
        count = len(per_split[split])
        print(f"  {split}.csv  {count:,} rows")
    if warnings:
        print("\nWarnings")
        for warning in warnings:
            print(f"  - {warning}")
    print(f"\nReport: {out_root / 'mixture_report.json'}")


if __name__ == "__main__":
    main()
