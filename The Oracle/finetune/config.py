"""Source registry and split policy for the Oracle mixed fine-tune.

A source describes where images come from, how their labels map onto Oracle's
binary real/fake task and which evaluation bucket they belong to. Images that
share a disjointness key (a generator, a source video, an artist, a folder)
always land in the same split. That is what makes the reported test numbers
honest: a generator or artist present in test never appears in training.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import BUCKETS

SPLITS = ("train", "val", "test")
LABELS = {"real": 0, "fake": 1}
_VALID_KEYS = {
    "name", "kind", "enabled", "dataset", "config", "split", "image_column",
    "label_column", "labels", "key_column", "limit", "max_side", "notes",
    "root", "label", "bucket", "label_file", "group_by", "extensions",
    "split_policy", "license", "on_error", "files", "revision", "caps",
}


class ConfigError(ValueError):
    """Raised for an unusable source specification."""


def load_config(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Source config not found: {path}")
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(config.get("sources"), list) or not config["sources"]:
        raise ConfigError("Source config must contain a non-empty 'sources' list")
    config.setdefault("seed", 42)
    config.setdefault("ratios", {"train": 0.70, "val": 0.15, "test": 0.15})
    ratios = config["ratios"]
    if set(ratios) != set(SPLITS):
        raise ConfigError("ratios must define exactly train, val, test")
    if min(ratios.values()) <= 0 or abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise ConfigError("ratios must be positive and sum to 1.0")
    names = set()
    for source in config["sources"]:
        validate_source(source)
        if source["name"] in names:
            raise ConfigError(f"Duplicate source name: {source['name']}")
        names.add(source["name"])
    return config


def validate_source(source: dict) -> None:
    unknown = set(source) - _VALID_KEYS
    if unknown:
        raise ConfigError(f"Source {source.get('name')!r} has unknown keys: {sorted(unknown)}")
    for field in ("name", "kind"):
        if not source.get(field):
            raise ConfigError(f"Every source needs a {field!r} field")
    kind = source["kind"]
    if kind == "hf":
        for field in ("dataset", "image_column", "label_column", "labels"):
            if field not in source:
                raise ConfigError(f"HF source {source['name']!r} is missing {field!r}")
        if not isinstance(source["labels"], dict) or not source["labels"]:
            raise ConfigError(f"HF source {source['name']!r} needs a non-empty labels map")
        for raw, spec in source["labels"].items():
            _validate_label_spec(source, raw, spec)
    elif kind == "zip":
        for field in ("dataset", "files", "labels"):
            if field not in source:
                raise ConfigError(f"Zip source {source['name']!r} is missing {field!r}")
        if not isinstance(source["files"], dict) or not source["files"]:
            raise ConfigError(f"Zip source {source['name']!r} needs a files map of "
                              "split -> archive path")
        if not isinstance(source["labels"], dict) or not source["labels"]:
            raise ConfigError(f"Zip source {source['name']!r} needs a non-empty labels map "
                              "of class folder -> label spec")
        for class_name, spec in source["labels"].items():
            _validate_label_spec(source, class_name, spec)
    elif kind == "folder":
        for field in ("root", "label", "bucket"):
            if field not in source:
                raise ConfigError(f"Folder source {source['name']!r} is missing {field!r}")
        if source["label"] not in LABELS:
            raise ConfigError(f"Folder source {source['name']!r} label must be real or fake")
        if source["bucket"] not in BUCKETS:
            raise ConfigError(f"Folder source {source['name']!r} has unknown bucket {source['bucket']!r}")
        policy = source.get("split_policy", "auto")
        if policy != "auto" and policy not in SPLITS:
            raise ConfigError(f"Folder source {source['name']!r} split_policy must be auto or {SPLITS}")
        if source.get("group_by", "folder") not in {"folder", "file"}:
            raise ConfigError(f"Folder source {source['name']!r} group_by must be folder or file")
    else:
        raise ConfigError(f"Source {source['name']!r} kind must be 'hf', 'zip' or 'folder'")


def _validate_label_spec(source: dict, raw: str, spec: dict) -> None:
    """One entry of a labels map: class, bucket, split and sampling rules."""
    if spec.get("label") not in LABELS:
        raise ConfigError(f"{source['name']!r} label {raw!r} must map to real or fake")
    if spec.get("bucket") not in BUCKETS:
        raise ConfigError(
            f"{source['name']!r} label {raw!r} has bucket {spec.get('bucket')!r}; "
            f"expected one of {list(BUCKETS)}")
    target = spec.get("split", "auto")
    if target != "auto" and target not in SPLITS:
        raise ConfigError(f"{source['name']!r} label {raw!r} split must be auto or {SPLITS}")
    unknown = set(spec) - {"label", "bucket", "key", "split", "unique", "limit", "notes"}
    if unknown:
        raise ConfigError(f"{source['name']!r} label {raw!r} has unknown keys: {sorted(unknown)}")


def split_for_key(key: str, ratios: dict, *, forced: str | None = None) -> str:
    """Deterministically assign a disjointness key to one split.

    Hashing the key (not the row) keeps every image from one video, artist or
    generator inside a single partition, independent of source order.
    """
    if forced and forced != "auto":
        return forced
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    position = int(digest[:8], 16) / 0xFFFFFFFF
    train_end = ratios["train"]
    val_end = train_end + ratios["val"]
    if position < train_end:
        return "train"
    if position < val_end:
        return "val"
    return "test"


def folder_group(source: dict, image_path: Path) -> str:
    """Group folder images so derived edits never cross a split boundary."""
    root = Path(source["root"]).resolve()
    relative = image_path.resolve().relative_to(root)
    if source.get("group_by", "folder") == "file":
        return f"{source['name']}:{relative.as_posix()}"
    parent = relative.parent.as_posix() or "."
    return f"{source['name']}:{parent}"
