"""Build clip manifests for Oracle audiovisual training from HuggingFace datasets.

A manifest is a CSV with columns ``path,video_label,audio_label,group`` where a
blank ``video_label`` or ``audio_label`` means that stream is absent for that
clip (the corresponding loss is masked out during training).

Right now two sources are wired:

* ``garystafford/deepfake-audio-detection`` -- audio clips with a balanced
  real/fake label. These yield clips with an audio track and **no** video,
  which is exactly how a video-absent audio clip should be represented.

* ``thenewsupercell/fixed-fakeavceleb`` -- the real HuggingFace dataset (not the
  mirror that returned null videos). It ships 4-way labels that map to
  ``video_label x audio_label`` exactly the way the three-head design expects,
  PLUS a ``video`` column holding a local path string.

  IMPORTANT: the ``video`` field in this dataset holds a **local path** such as
  ``/kaggle/working/new_video_dataset/...mp4`` with ``bytes: None``. The files are
  not hosted on HuggingFace. A manifest built from this source is only usable if
  you also have the videos locally at those paths (or have remounted them under a
  single root). The builder will flag every row whose video path does not resolve
  so you can see exactly which clips are missing before you start training.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROWS_URL = "https://datasets-server.huggingface.co/rows"

# ---------------------------------------------------------------------------
# HF rows-server pagination envelope unwrapping
# ---------------------------------------------------------------------------

def _unwrap_rows(raw_rows):
    """Unwrap HF rows-server pagination envelope when present.

    The rows API can return either a flat list of inner row-dicts (rare) or the
    paginated envelope:

        {
          "row_idx": int,
          "row": {...},
          "truncated_cells": [...]
        }

    This helper normalises both into a list of the inner row dicts.
    """
    unwrapped = []
    for item in raw_rows:
        if isinstance(item, dict) and "row" in item:
            unwrapped.append(item["row"])
        else:
            unwrapped.append(item)
    return unwrapped


# ---------------------------------------------------------------------------
# Small retry helpers for the flaky HF rows server on this host
# ---------------------------------------------------------------------------

def _get_rows(source, offset, length=100, attempts=6, backoff=4, timeout=120):
    """GET the rows API with retries on network errors AND transient 429/502/503/504."""
    last_err = None
    for i in range(attempts):
        try:
            resp = requests.get(
                ROWS_URL,
                timeout=120,
                params={
                    "dataset": source.dataset,
                    "config": source.config,
                    "split": source.split,
                    "offset": offset,
                    "length": length,
                },
            )
        except requests.RequestException as e:
            last_err = e
            print(f"    rows attempt {i + 1}/{attempts} failed: {e}", file=sys.stderr)
            if i < attempts - 1:
                time.sleep(backoff * (i + 1))
                continue
            raise
        if resp.status_code in (429, 500, 502, 503, 504):
            last_err = requests.HTTPError(
                f"rows API {resp.status_code} for {source.dataset}/{source.split} "
                f"offset {offset}: {resp.text[:200]}"
            )
            print(
                f"    rows attempt {i + 1}/{attempts}: status {resp.status_code} ({resp.reason}), retrying...",
                file=sys.stderr,
            )
            if i < attempts - 1:
                time.sleep(backoff * (i + 1))
                continue
            raise last_err
        if not resp.ok:
            raise requests.HTTPError(
                f"rows API {resp.status_code} for {source.dataset}/{source.split} "
                f"offset {offset}: {resp.text[:200]}"
            )
        return resp
    raise last_err


def _download_blob(url, timeout=120, attempts=3, backoff=2, retry_on=(429, 500, 502, 503, 504), source=None):
    """Download a single blob with a couple of retries; retries transient HTTP 429/500/502/503/504."""
    last_err = None
    for i in range(attempts):
        try:
            resp = requests.get(url, timeout=timeout)
        except requests.RequestException as e:
            last_err = e
            if i < attempts - 1:
                time.sleep(backoff * (i + 1))
                continue
            raise
        if resp.status_code in retry_on:
            last_err = requests.HTTPError(
                f"blob fetch {resp.status_code} for {url}: {resp.text[:200]}"
            )
            if i < attempts - 1:
                time.sleep(backoff * (i + 1))
                continue
            raise last_err
        if not resp.ok:
            last_err = requests.HTTPError(
                f"blob fetch {resp.status_code} for {url}: {resp.text[:200]}"
            )
            if i < attempts - 1:
                time.sleep(backoff * (i + 1))
                continue
            raise last_err
        return resp
    raise last_err


# ---------------------------------------------------------------------------
# Audio source + manifest (GaryStafford)
# ---------------------------------------------------------------------------

FOUR_WAY_LABEL_NAMES = (
    "RealVideo-RealAudio",
    "RealVideo-FakeAudio",
    "FakeVideo-RealAudio",
    "FakeVideo-FakeAudio",
)


def _label_is_four_way(label_value) -> bool:
    if isinstance(label_value, str):
        return label_value in FOUR_WAY_LABEL_NAMES
    if isinstance(label_value, int):
        return 0 <= label_value < len(FOUR_WAY_LABEL_NAMES)
    return False


def _four_way_rows(raw_rows, label_field, video_path_field, group_field):
    out = []
    for row in raw_rows:
        label = row.get(label_field)
        if not _label_is_four_way(label):
            continue
        video_path = None
        if video_path_field:
            v = row.get(video_path_field)
            video_path = v.get("path") if isinstance(v, dict) else v
        out.append(
            {
                "label": label,
                "video_path": video_path,
                "source": row.get(group_field) if group_field else None,
            }
        )
    return out


def _audio_rows(raw_rows, label_field, audio_field):
    out = []
    for row in raw_rows:
        label = row.get(label_field)
        aud = row.get(audio_field)
        if label is None or not isinstance(aud, list) or not aud:
            continue
        blob = aud[0]
        if not isinstance(blob, dict) or "src" not in blob:
            continue
        fake = int(label) == 1
        out.append({"fake": bool(fake), "url": blob["src"]})
    return out


# ---------------------------------------------------------------------------
# Manifest builders
# ---------------------------------------------------------------------------

def fetch_audio_manifest(source, n=None, dest=None):
    """Download a balanced audio-only manifest from the rows API.

    Returns ClipRecords where ``video_label`` is blank (no video stream) and
    ``audio_label`` is 0/1.

    Fetches *until both classes have at least* ``n`` clips (so the manifest is
    balanced real/fake). ``n`` is per-class, not total.
    """
    offset = 0
    real_items: list[dict] = []
    fake_items: list[dict] = []
    dest = dest or Path("data/av/audio_downloads")
    dest.mkdir(parents=True, exist_ok=True)
    n = n or 10 ** 9
    expected = source.expected_n if source.expected_n else None
    retry_on = (429, 500, 502, 503, 504)

    def _download_one(item):
        out_path = dest / f"{len(real_items) + len(fake_items):05d}.flac"
        if out_path.is_file():
            return True
        try:
            blob = _download_blob(item["url"], timeout=120)
        except requests.RequestException as e:
            print(
                f"    download failed for {item['url'][:70]}: {e}",
                file=sys.stderr,
            )
            return False
        if not blob.ok:
            return False
        out_path.write_bytes(blob.content)
        return True

    while len(real_items) < n or len(fake_items) < n:
        # Fetch the rows page with retries (SSL EOF etc. are common on this host)
        try:
            resp = _get_rows(source, offset, length=100)
        except requests.RequestException as e:
            print(f"could not fetch rows at offset {offset}: {e}", file=sys.stderr)
            break
        if resp.status_code in retry_on:
            print(
                f"rows API {resp.status_code} for {source.dataset} offset {offset} "
                f"({resp.reason}), retrying...",
                file=sys.stderr,
            )
            offset += 100
            time.sleep(4.0)
            continue
        if not resp.ok:
            print(
                f"rows API {resp.status_code} for {source.dataset}: "
                f"{resp.text[:200]}",
                file=sys.stderr,
            )
            break

        page = resp.json().get("rows", [])
        inner = _unwrap_rows(page)
        rows = _audio_rows(inner, source.label_field, source.audio_field)
        print(
            f"parsing page offset {offset}: raw_rows={len(page)} "
            f"unwrapped={len(inner)} parsed={len(rows)} "
            f"(real so far {len(real_items)}, fake so far {len(fake_items)})"
        )

        if not rows:
            break

        for item in rows:
            if item["fake"]:
                if len(fake_items) < n and _download_one(item):
                    fake_items.append(item)
            else:
                if len(real_items) < n and _download_one(item):
                    real_items.append(item)

        offset += 100
        if expected is not None and offset >= expected:
            break

    if not real_items and not fake_items:
        raise SystemExit(f"no audio rows fetched from {source.dataset}")

    records = []
    order: list[tuple[dict, bool]] = [(
        item, False
    ) for item in real_items] + [(
        item, True
    ) for item in fake_items]
    for i, (item, is_fake) in enumerate(order):
        out_path = dest / f"{i:05d}.flac"
        records.append(
            ClipRecord(
                path=str(out_path),
                video_label=None,
                audio_label=1 if is_fake else 0,
                group=f"garystafford:{i:05d}",
            )
        )
    return records, {
        "n_real": len(real_items),
        "n_fake": len(fake_items),
        "n_total": len(real_items) + len(fake_items),
    }

def fetch_audio_manifest_hf(dest=None, n=200, dataset_name="SpeechAntiSpoofingBenchmarks/ASVspoof2021_DF",
                            split="test"):
    """Download a balanced audio-only manifest from a Hugging Face audio dataset.

    Uses the ``datasets`` library with audio decoding disabled, so we only
    need the raw bytes (no torchcodec). Saves each clip as a flac/wav file
    under ``dest`` and returns ClipRecords with ``audio_label`` 0 (bonafide)
    or 1 (spoof). ``n`` is per class.
    """
    try:
        from datasets import load_dataset, Audio
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"datasets library unavailable: {e}")

    dest = Path(dest or "data/av/audio_downloads")
    dest.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(dataset_name, split=split, streaming=True)
    # disable audio decoding -> we get raw bytes + path
    try:
        ds = ds.cast_column("audio", Audio(decode=False))
    except Exception:
        pass

    real_items = []
    fake_items = []
    idx = 0
    it = iter(ds)
    while len(real_items) < n or len(fake_items) < n:
        try:
            row = next(it)
        except StopIteration:
            break
        except Exception as e:  # noqa: BLE001
            print(f"  stream error: {e}", file=sys.stderr)
            break
        label = row.get("label")
        # ClassLabel or int: 0 = bonafide/real, 1 = spoof/fake
        is_fake = bool(int(label) == 1) if label is not None else False
        audio = row.get("audio") or {}
        blob = audio.get("bytes") if isinstance(audio, dict) else None
        path_hint = audio.get("path") if isinstance(audio, dict) else None
        if not blob:
            continue
        if is_fake and len(fake_items) >= n:
            continue
        if (not is_fake) and len(real_items) >= n:
            continue
        ext = ".flac"
        if path_hint:
            suffix = Path(path_hint).suffix
            if suffix:
                ext = suffix
        out_path = dest / f"hf_{idx:05d}{ext}"
        if not out_path.is_file():
            try:
                out_path.write_bytes(blob)
            except OSError as e:
                print(f"    write failed {out_path}: {e}", file=sys.stderr)
                continue
        if is_fake:
            fake_items.append(out_path)
        else:
            real_items.append(out_path)
        idx += 1
        if idx % 50 == 0:
            print(f"  hf audio: real={len(real_items)} fake={len(fake_items)}", flush=True)

    if not real_items and not fake_items:
        raise SystemExit(f"no audio rows fetched from {dataset_name}")

    records = []
    for i, p in enumerate(real_items):
        records.append(ClipRecord(
            path=str(p), video_label=None, audio_label=0,
            group=f"hf_audio:{i:05d}",
        ))
    for i, p in enumerate(fake_items):
        records.append(ClipRecord(
            path=str(p), video_label=None, audio_label=1,
            group=f"hf_audio:{len(real_items)+i:05d}",
        ))
    return records, {
        "n_real": len(real_items),
        "n_fake": len(fake_items),
        "n_total": len(real_items) + len(fake_items),
    }



def build_video_manifest(source, video_root=None, n=None, seed=0):
    """Read the 4-way labels and (optionally resolved) video paths.

    Returns records plus a stats dict. ``video_root``, if given, is prepended to
    each row's video path so the builder can be pointed at a mounted copy.
    """
    rng = np.random.default_rng(seed)
    offset = 0
    raw = []
    n = n or 10 ** 9
    expected = source.expected_n if source.expected_n else None

    while len(raw) < n:
        try:
            resp = _get_rows(source, offset, length=100)
        except requests.RequestException as e:
            print(f"could not fetch rows at offset {offset}: {e}", file=sys.stderr)
            break
        if not resp.ok:
            print(
                f"rows API {resp.status_code} for {source.dataset}: "
                f"{resp.text[:200]}",
                file=sys.stderr,
            )
            break

        page = resp.json().get("rows", [])
        inner = _unwrap_rows(page)
        batch = _four_way_rows(
            inner, source.label_field, source.video_path_field, source.group_field
        )
        if not batch:
            break
        raw.extend(batch)
        offset += 100
        if expected is not None and offset >= expected:
            break

    records = []
    stats = {
        "n_rows_read": len(raw),
        "n_resolved": 0,
        "n_unresolved": 0,
        "by_type": {},
        "unresolved_examples": [],
    }
    for item in raw:
        label = item["label"]
        if isinstance(label, int) and 0 <= label < len(FOUR_WAY_LABEL_NAMES):
            label = FOUR_WAY_LABEL_NAMES[label]
        video_path = item["video_path"]
        group = item["source"] or f"av:{len(records)}"

        resolved = None
        if video_path:
            candidate = Path(video_path)
            if video_root is not None and not candidate.is_absolute():
                candidate = video_root / candidate
            if candidate.is_file():
                resolved = str(candidate)
        if resolved:
            stats["n_resolved"] += 1
        else:
            stats["n_unresolved"] += 1
            if len(stats["unresolved_examples"]) < 8:
                stats["unresolved_examples"].append(video_path)

        video_label = (
            0 if label in ("RealVideo-FakeAudio", "RealVideo-RealAudio") else 1
        )
        audio_label = (
            0 if label in ("RealVideo-RealAudio", "FakeVideo-RealAudio") else 1
        )

        if len(records) >= n:
            break
        records.append(
            ClipRecord(
                path=resolved or video_path or "",
                video_label=video_label if resolved else None,
                audio_label=audio_label if resolved else None,
                group=group,
            )
        )
        stats["by_type"][label] = stats["by_type"].get(label, 0) + 1

    return records, stats


# ---------------------------------------------------------------------------
# FaceForensics++ local builder
# ---------------------------------------------------------------------------

# Manipulation folder -> class index in MANIPULATION_TYPES.
# (real, deepfake, face2face, faceswap, neuraltextures)
FFPP_MANIPULATION_CLASSES: dict[str, int] = {
    "Deepfakes": 1,
    "Face2Face": 2,
    "FaceSwap": 3,
    "NeuralTextures": 4,
    # FaceShifter is a swap variant; fold it into the faceswap class.
    "FaceShifter": 3,
}


def _ffpp_group_from_name(name: str) -> str:
    """Group key from a FF++ clip filename stem (e.g. '000_003' -> '000')."""
    stem = Path(name).stem
    return stem.split("_")[0]


def build_ffpp_manifest(root, compression="c23", manipulations=None,
                        limit=None, seed=0, include_faceshifter=False):
    """Walk a local FaceForensics++ tree and build ClipRecords.

    Expected layout (produced by the official download script)::

        <root>/original_sequences/youtube/<compression>/videos/*.mp4
        <root>/manipulated_sequences/<Method>/<compression>/videos/*.mp4

    ``compression`` is one of ``raw``, ``c0``, ``c23``, ``c40`` (default c23).
    Real clips get ``video_label=0``; each manipulation method gets its own
    class index so the model learns to name the manipulation, not just fake.
    """
    root = Path(root)
    if manipulations is None:
        manipulations = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
    if include_faceshifter:
        manipulations = list(manipulations) + ["FaceShifter"]

    records: list[ClipRecord] = []
    stats: dict = {"by_type": {}, "n_real": 0, "n_fake": 0, "missing": []}

    # Resolve the actual data root. Supports two layouts:
    #   1. Official FF++:  <root>/original_sequences/... + <root>/manipulated_sequences/...
    #   2. HF mirror (bitmind/FaceForensicsC23): a single folder containing
    #      real/, Deepfakes/, Face2Face/, FaceSwap/, NeuralTextures/, ... (all c23)
    #      possibly nested under <root>/FaceForensics++_C23/
    def _find_flat_root(r):
        """Return a directory that contains method folders (possibly nested under 'fake')."""
        wanted = {"real", "deepfakes", "face2face", "faceswap", "neuraltextures",
                  "faceshifter", "deepfakedetection"}
        def _subs(d):
            try:
                return {p.name.lower() for p in d.iterdir() if p.is_dir()}
            except OSError:
                return set()
        def _is_flat(d):
            s = _subs(d)
            if len(s & wanted) >= 2:
                return True
            # a 'fake' folder containing >=2 methods
            if "fake" in s:
                fk = d / "fake"
                if len(_subs(fk) & wanted) >= 2:
                    return True
                for alt in ("Fake", "FAKE"):
                    fk2 = d / alt
                    if len(_subs(fk2) & wanted) >= 2:
                        return True
            # contains both real and fake
            if "real" in s and "fake" in s:
                return True
            return False
        # BFS up to depth 4
        from collections import deque
        seen = set()
        q = deque([(r, 0)])
        while q:
            d, depth = q.popleft()
            if d in seen:
                continue
            seen.add(d)
            if not d.is_dir():
                continue
            if _is_flat(d):
                return d
            if depth < 4:
                try:
                    for child in d.iterdir():
                        if child.is_dir():
                            q.append((child, depth + 1))
                except OSError:
                    pass
        return None

    flat_root = _find_flat_root(root)
    standard = (root / "original_sequences").is_dir() or any(
        (p / "original_sequences").is_dir() for p in [root] + list(root.iterdir() if root.is_dir() else [])
    )

    # Map a folder name to its manipulation method (case-insensitive).
    folder_to_method = {
        "real": None, "original": None,
        "deepfakes": "Deepfakes", "deepfakedetection": "Deepfakes",
        "face2face": "Face2Face", "faceswap": "FaceSwap",
        "neuraltextures": "NeuralTextures", "faceshifter": "FaceShifter",
    }

    if flat_root is not None and not (root / "original_sequences").is_dir():
        # Flat layout (HF mirror): each subfolder is a method (or 'real').
        # Some mirrors (e.g. bitmind/FaceForensicsC23) split into
        #   <container>/real/  and  <container>/fake/<Method>/
        # so 'real' may live as a SIBLING of flat_root rather than inside it.
        # Collect candidate real folders from flat_root itself and its parent.
        real_candidates = []
        for cand_name in ("real", "original", "originals", "real_videos", "youtube"):
            for base in (flat_root, flat_root.parent, root):
                p = base / cand_name
                if p.is_dir() and p not in real_candidates:
                    real_candidates.append(p)
        # Also treat any folder whose name contains 'real'/'original' as real.
        for base in (flat_root, flat_root.parent, root):
            if not base.is_dir():
                continue
            try:
                for child in base.iterdir():
                    if child.is_dir() and child not in real_candidates:
                        nl = child.name.lower()
                        if "real" in nl or "original" in nl:
                            real_candidates.append(child)
            except OSError:
                pass

        # Real clips (from any real candidate folder).
        for rd in real_candidates:
            for video_path in sorted(rd.rglob("*.mp4")):
                if limit is not None and stats["n_real"] >= limit:
                    break
                records.append(ClipRecord(
                    path=str(video_path), video_label=0, audio_label=None,
                    group=f"ffpp:real:{_ffpp_group_from_name(video_path.name)}",
                ))
                stats["n_real"] += 1

        # Manipulation folders: direct children of flat_root (or of flat_root/fake).
        method_dirs = []
        for base in (flat_root, flat_root / "fake", flat_root / "Fake"):
            if base.is_dir():
                for child in sorted(base.iterdir()):
                    if child.is_dir() and child not in method_dirs:
                        method_dirs.append(child)
        # de-dupe while preserving order
        seen = set(); uniq = []
        for d in method_dirs:
            if d in seen: continue
            seen.add(d); uniq.append(d)
        method_dirs = uniq

        for d in method_dirs:
            if not d.is_dir():
                continue
            method = folder_to_method.get(d.name.lower())
            # fallback: name contains a known method keyword
            if method is None:
                nl = d.name.lower()
                for key, m in (("deepfake", "Deepfakes"), ("face2face", "Face2Face"),
                               ("faceswap", "FaceSwap"), ("neuraltexture", "NeuralTextures"),
                               ("faceshifter", "FaceShifter")):
                    if key in nl:
                        method = m
                        break
            if method is None:
                # skip real folders already handled
                if "real" in d.name.lower() or "original" in d.name.lower():
                    continue
                continue
            if method not in manipulations:
                continue
            cls = FFPP_MANIPULATION_CLASSES.get(method)
            if cls is None:
                continue
            per_method = 0
            for video_path in sorted(d.rglob("*.mp4")):
                if limit is not None and per_method >= limit:
                    break
                records.append(ClipRecord(
                    path=str(video_path), video_label=cls, audio_label=None,
                    group=f"ffpp:{method}:{_ffpp_group_from_name(video_path.name)}",
                ))
                stats["by_type"][method] = stats["by_type"].get(method, 0) + 1
                stats["n_fake"] += 1
                per_method += 1
        # track missing
        if not records:
            stats["missing"].append(str(flat_root))
    else:
        # Standard layout.
        real_dir = root / "original_sequences" / "youtube" / compression / "videos"
        if not real_dir.is_dir():
            candidates = list((root / "original_sequences").rglob(compression)) if (root / "original_sequences").is_dir() else []
            for c in candidates:
                if (c / "videos").is_dir():
                    real_dir = c / "videos"
                    break
        if real_dir.is_dir():
            for video_path in sorted(real_dir.glob("*.mp4")):
                if limit is not None and stats["n_real"] >= limit:
                    break
                records.append(ClipRecord(
                    path=str(video_path), video_label=0, audio_label=None,
                    group=f"ffpp:real:{_ffpp_group_from_name(video_path.name)}",
                ))
                stats["n_real"] += 1
        else:
            stats["missing"].append(str(real_dir))

        for method in manipulations:
            cls = FFPP_MANIPULATION_CLASSES.get(method)
            if cls is None:
                continue
            method_dir = (root / "manipulated_sequences" / method / compression
                          / "videos")
            if not method_dir.is_dir():
                candidates = list((root / "manipulated_sequences" / method).rglob(compression)) if (root / "manipulated_sequences" / method).is_dir() else []
                for c in candidates:
                    if (c / "videos").is_dir():
                        method_dir = c / "videos"
                        break
            if not method_dir.is_dir():
                stats["missing"].append(str(method_dir))
                continue
            per_method = 0
            for video_path in sorted(method_dir.glob("*.mp4")):
                if limit is not None and per_method >= limit:
                    break
                records.append(ClipRecord(
                    path=str(video_path), video_label=cls, audio_label=None,
                    group=f"ffpp:{method}:{_ffpp_group_from_name(video_path.name)}",
                ))
                stats["by_type"][method] = stats["by_type"].get(method, 0) + 1
                stats["n_fake"] += 1
                per_method += 1

    if not records:
        raise SystemExit(
            f"no FF++ videos found under {root}; check --root and "
            f"--compression. Missing: {stats['missing']}"
        )
    return records, stats


def build_ffpp_manifest_cli(args):
    print(f"scanning FaceForensics++ under {args.root} ...")
    records, stats = build_ffpp_manifest(
        args.root, compression=args.compression,
        manipulations=args.manipulations, limit=args.limit,
        seed=args.seed, include_faceshifter=args.include_faceshifter,
    )
    print(json.dumps(stats, indent=2))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train, val, test = split_manifest(records, tuple(args.split), seed=args.seed)
    for name, split in (("train", train), ("val", val), ("test", test)):
        write_manifest(args.output_dir / f"{name}.csv", split)
        from collections import Counter
        c = Counter(r.video_label for r in split)
        print(f"wrote {args.output_dir / name}.csv  ({len(split)} clips)  labels={dict(c)}")
    return 0


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def build_image_folder_manifest(root, class_names, limit=None, seed=0):
    """Build an image-only manifest from a folder tree of class subfolders.

    ``root/<class_name>/*.{jpg,png,...}`` becomes one ClipRecord per image with
    ``video_label=<class index>`` and ``audio_label=None`` (image-only). The
    class index comes from the position of the class name in ``class_names``, so
    the folder names must match the model's manipulation-type names (or be
    remapped with ``--class-names``).

    This is how AI-generated art, real paintings and real photos are fed to the
    Truth Oracle: each becomes a single-frame clip scored by the image head.
    """
    root = Path(root)
    if class_names is None:
        class_names = sorted(p.name for p in root.iterdir() if p.is_dir())
    name_to_idx = {name: i for i, name in enumerate(class_names)}
    records: list[ClipRecord] = []
    stats = {"by_class": {}, "n_total": 0, "skipped_folders": []}
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        if folder.name not in name_to_idx:
            stats["skipped_folders"].append(folder.name)
            continue
        cls = name_to_idx[folder.name]
        count = 0
        for img_path in sorted(folder.rglob("*")):
            if img_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if limit is not None and count >= limit:
                break
            records.append(ClipRecord(
                path=str(img_path), video_label=cls, audio_label=None,
                group=f"img:{folder.name}:{img_path.stem}",
            ))
            count += 1
            stats["n_total"] += 1
        stats["by_class"][folder.name] = count
    if not records:
        raise SystemExit(
            f"no images found under {root}; check --root and --class-names. "
            f"skipped={stats['skipped_folders']}"
        )
    return records, stats


def build_image_folder_manifest_cli(args):
    class_names = args.class_names
    print(f"scanning image folders under {args.root} ...")
    records, stats = build_image_folder_manifest(
        args.root, class_names=class_names, limit=args.limit, seed=args.seed,
    )
    print(json.dumps(stats, indent=2))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train, val, test = split_manifest(records, tuple(args.split), seed=args.seed)
    for name, split in (("train", train), ("val", val), ("test", test)):
        write_manifest(args.output_dir / f"{name}.csv", split)
        from collections import Counter
        c = Counter(r.video_label for r in split)
        print(f"wrote {args.output_dir / name}.csv  ({len(split)} clips)  labels={dict(c)}")
    return 0


def split_manifest(records, ratios, seed=0):
    """Split by group so no source leaks across splits."""
    rng = np.random.default_rng(seed)
    groups = {}
    for r in records:
        groups.setdefault(r.group, []).append(r)
    group_ids = list(groups.keys())
    rng.shuffle(group_ids)
    total = sum(ratios)
    counts = [int(round(r / total * len(records))) for r in ratios]
    counts[-1] = len(records) - sum(counts[:-1])
    out = [[] for _ in ratios]
    idx = 0
    for g in group_ids:
        for r in groups[g]:
            while idx < len(ratios) - 1 and len(out[idx]) >= counts[idx]:
                idx += 1
            if idx < len(ratios):
                out[idx].append(r)
    return out


# ---------------------------------------------------------------------------
# CLI entry points
# ---------------------------------------------------------------------------

def build_audio_manifest_cli(args):
    source = SourceSpec(**AUDIO_SOURCE)
    print(f"fetching audio from {source.dataset} ...")
    records, stats = fetch_audio_manifest(source, n=args.n, dest=args.dest)
    print(f"downloaded {len(records)} audio clips {stats}")
    train, val, test = split_manifest(records, tuple(args.split), seed=0)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, split in (("train", train), ("val", val), ("test", test)):
        write_manifest(args.output / f"{name}.csv", split)
        print(f"wrote {args.output / name}.csv  ({len(split)} clips)")
    return 0

def build_audio_manifest_hf_cli(args):
    print(f"fetching audio from HF {args.dataset} ...")
    records, stats = fetch_audio_manifest_hf(
        dest=args.dest, n=args.n, dataset_name=args.dataset
    )
    print(f"downloaded {len(records)} audio clips {stats}")
    train, val, test = split_manifest(records, tuple(args.split), seed=0)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, split in (("train", train), ("val", val), ("test", test)):
        write_manifest(args.output / f"{name}.csv", split)
        print(f"wrote {args.output / name}.csv  ({len(split)} clips)")
    return 0


def build_video_manifest_cli(args):
    source = SourceSpec(**VIDEO_SOURCE)
    print(f"reading video labels from {source.dataset} ...")
    records, stats = build_video_manifest(
        source, video_root=args.video_root, n=args.n, seed=args.seed
    )
    print(json.dumps(stats, indent=2))
    if stats["n_resolved"] == 0:
        print(
            "WARNING: no video files resolved. Point --video-root at a copy "
            "of the videos.",
            file=sys.stderr,
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train, val, test = split_manifest(records, tuple(args.split), seed=args.seed)
    for name, split in (("train", train), ("val", val), ("test", test)):
        write_manifest(args.output_dir / f"{name}.csv", split)
        print(f"wrote {args.output_dir / name}.csv  ({len(split)} clips)")
        n_resolved = sum(1 for r in split if r.video_label is not None)
        print(f"   resolved (trainable) clips: {n_resolved}")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command")

    audio_p = sub.add_parser(
        "audio", help="build an audio-only manifest from GaryStafford"
    )
    audio_p.add_argument(
        "--n", type=int, default=200, help="clips to download per class"
    )
    audio_p.add_argument(
        "--dest", type=Path, default=Path("data/av/audio_downloads")
    )
    audio_p.add_argument(
        "--output", type=Path, required=True, help="manifest CSV to write"
    )
    audio_p.add_argument(
        "--split", nargs=3, type=float, default=(0.8, 0.1, 0.1)
    )

    ffpp_p = sub.add_parser(
        "ffpp", help="build a manifest from a local FaceForensics++ tree"
    )
    ffpp_p.add_argument("--root", type=Path, required=True,
                        help="path to the FaceForensics++ root directory")
    ffpp_p.add_argument("--compression", default="c23",
                        help="compression level: raw/c0/c23/c40 (default c23)")
    ffpp_p.add_argument("--output-dir", type=Path, required=True,
                        help="directory to write train/val/test CSVs")
    ffpp_p.add_argument("--split", nargs=3, type=float, default=(0.7, 0.15, 0.15))
    ffpp_p.add_argument("--seed", type=int, default=0)
    ffpp_p.add_argument("--limit", type=int, default=None,
                        help="max clips per manipulation (for quick runs)")
    ffpp_p.add_argument("--manipulations", nargs="+",
                        default=["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"],
                        help="manipulation folders to include")
    ffpp_p.add_argument("--include-faceshifter", action="store_true")

    video_p = sub.add_parser(
        "video", help="build a video manifest from FakeAVCeleb labels"
    )
    video_p.add_argument(
        "--video-root",
        type=Path,
        default=None,
        help="root under which the dataset's video paths live",
    )
    video_p.add_argument(
        "--n", type=int, default=None, help="max clips to take"
    )
    video_p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="directory to write train/val/test CSVs",
    )
    video_p.add_argument(
        "--split", nargs=3, type=float, default=(0.7, 0.15, 0.15)
    )
    video_p.add_argument("--seed", type=int, default=0)

    audio_hf_p = sub.add_parser(
        "audio-hf", help="build an audio-only manifest from a HuggingFace audio dataset (ASVspoof)"
    )
    audio_hf_p.add_argument(
        "--n", type=int, default=200, help="clips to download per class"
    )
    audio_hf_p.add_argument(
        "--dest", type=Path, default=Path("data/av/audio_downloads")
    )
    audio_hf_p.add_argument(
        "--output", type=Path, required=True, help="manifest CSV to write"
    )
    audio_hf_p.add_argument(
        "--split", nargs=3, type=float, default=(0.8, 0.1, 0.1)
    )
    audio_hf_p.add_argument(
        "--dataset", default="SpeechAntiSpoofingBenchmarks/ASVspoof2021_DF",
        help="HF dataset name (default ASVspoof2021_DF)"
    )

    img_p = sub.add_parser(
        "image-folder", help="build an image-only manifest from class subfolders"
    )
    img_p.add_argument("--root", type=Path, required=True,
                      help="root with one subfolder per class")
    img_p.add_argument("--class-names", nargs="+", default=None,
                      help="class names in index order (folder names must match)")
    img_p.add_argument("--output-dir", type=Path, required=True,
                      help="directory to write train/val/test CSVs")
    img_p.add_argument("--split", nargs=3, type=float, default=(0.8, 0.1, 0.1))
    img_p.add_argument("--seed", type=int, default=0)
    img_p.add_argument("--limit", type=int, default=None,
                      help="max images per class")

    args = parser.parse_args()
    if args.command == "audio":
        return build_audio_manifest_cli(args)
    if args.command == "audio-hf":
        return build_audio_manifest_hf_cli(args)
    if args.command == "ffpp":
        return build_ffpp_manifest_cli(args)
    if args.command == "video":
        return build_video_manifest_cli(args)
    if args.command == "image-folder":
        return build_image_folder_manifest_cli(args)
    parser.print_help()
    return 1


# ---------------------------------------------------------------------------
# Imports + source registry (imported lazily so this module can be probed
# standalone without av_dataset on the path)
# ---------------------------------------------------------------------------

from oracle.dataset import ClipRecord, write_manifest  # noqa: E402


_AUDIO_SOURCE_DICT = {
    "dataset": "garystafford/deepfake-audio-detection",
    "config": "default",
    "split": "train",
    "label_field": "label",
    "audio_field": "audio",
    "expected_n": 1866,
    "license": "CC-BY-4.0",
}

_VIDEO_SOURCE_DICT = {
    "dataset": "thenewsupercell/fixed-fakeavceleb",
    "config": "default",
    "split": "train",
    "label_field": "label",
    "video_path_field": "video",
    "group_field": "source",
    "expected_n": 15999,
    "license": "No license declared on the mirror (underlying FakeAVCeleb is "
    "research-only)",
}


@dataclass
class SourceSpec:
    dataset: str
    config: str
    split: str
    label_field: str
    audio_field: str | None = None
    video_path_field: str | None = None
    group_field: str | None = None
    expected_n: int | None = None
    license: str = ""


AUDIO_SOURCE = _AUDIO_SOURCE_DICT
VIDEO_SOURCE = _VIDEO_SOURCE_DICT


if __name__ == "__main__":
    raise SystemExit(main())
