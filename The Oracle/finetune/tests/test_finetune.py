"""Tests for the Oracle mixed fine-tune pipeline.

These run offline: the Hub stream is replaced by an in-memory iterator, so the
label mapping, disjointness rules, de-duplication, hard negatives, dataset
construction and threshold selection are all exercised without downloading a
single dataset.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from finetune import build_mixture, metrics
from finetune.config import ConfigError, load_config, split_for_key
from finetune.dataset import OracleMixtureDataset
from finetune.hard_negatives import VARIANTS, hard_negative_variants


def _image(seed: int, size=(48, 32)) -> Image.Image:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, (*size[::-1], 3), dtype=np.uint8)
    return Image.fromarray(pixels)


def _write_config(tmp_path: Path, sources: list[dict], ratios=None) -> Path:
    config = {"seed": 5, "ratios": ratios or {"train": 0.6, "val": 0.2, "test": 0.2},
              "sources": sources}
    path = tmp_path / "sources.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


# ---------------------------------------------------------------- split policy

def test_split_for_key_is_deterministic_and_forced_wins():
    ratios = {"train": 0.6, "val": 0.2, "test": 0.2}
    first = split_for_key("ffpp:video-7", ratios)
    assert first == split_for_key("ffpp:video-7", ratios)
    assert first in {"train", "val", "test"}
    assert split_for_key("anything", ratios, forced="test") == "test"
    assert split_for_key("anything", ratios, forced="auto") in {"train", "val", "test"}


def test_split_for_key_spreads_many_keys():
    ratios = {"train": 0.7, "val": 0.15, "test": 0.15}
    counts = {"train": 0, "val": 0, "test": 0}
    for index in range(4000):
        counts[split_for_key(f"key-{index}", ratios)] += 1
    assert counts["train"] > counts["val"] > 100
    assert counts["test"] > 100


# ------------------------------------------------------------ config validation

def test_config_rejects_unknown_bucket(tmp_path):
    path = _write_config(tmp_path, [{
        "name": "bad", "kind": "hf", "dataset": "x/y", "image_column": "image",
        "label_column": "label", "labels": {"0": {"label": "fake", "bucket": "nope"}},
    }])
    with pytest.raises(ConfigError):
        load_config(path)


def test_config_rejects_bad_ratios(tmp_path):
    path = _write_config(tmp_path, [{
        "name": "ok", "kind": "hf", "dataset": "x/y", "image_column": "image",
        "label_column": "label", "labels": {"0": {"label": "fake", "bucket": "synthetic_art"}},
    }], ratios={"train": 0.5, "val": 0.2, "test": 0.2})
    with pytest.raises(ConfigError):
        load_config(path)


def test_shipped_source_config_is_valid():
    config = load_config(Path(__file__).resolve().parents[1] / "sources.json")
    names = [source["name"] for source in config["sources"]]
    assert "ffpp_replay" in names
    assert len(names) == len(set(names))


# ------------------------------------------------------------------- HF stream

def _fake_rows(count_per_label: int = 4):
    rows = []
    for index in range(count_per_label):
        rows.append({"label": 1, "video_id": f"vid-{index // 2}",
                     "image": _image(index)})
        rows.append({"label": 0, "video_id": f"vid-{index // 2}",
                     "image": _image(1000 + index)})
    rows.append({"label": 2, "video_id": "vid-ref", "image": _image(7)})
    return rows


def test_collect_hf_maps_labels_keys_and_skips_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(build_mixture, "_iter_hf_rows",
                        lambda *args, **kwargs: iter(_fake_rows()))
    source = {
        "name": "ffpp", "kind": "hf", "dataset": "x/y", "image_column": "image",
        "label_column": "label", "key_column": "video_id",
        "labels": {
            "1": {"label": "real", "bucket": "ffpp", "limit": 3, "split": "train"},
            "0": {"label": "fake", "bucket": "ffpp", "limit": 2},
        },
    }
    config = {"seed": 5, "ratios": {"train": 0.7, "val": 0.15, "test": 0.15}}
    rows = build_mixture.collect_hf(source, config, tmp_path, 64, 16, None, 1.0, False)
    rows, conflicts = build_mixture.resolve_splits(rows, config["ratios"])

    # Row.label: 0 = real, 1 = fake. The caps allow 3 real and 2 fake images.
    labels = sorted(row.label for row in rows)
    assert labels == [0, 0, 0, 1, 1]
    assert all(row.bucket == "ffpp" for row in rows)
    real = [row for row in rows if row.label == 0]
    assert {row.split for row in real} == {"train"}  # forced split wins
    # video_id is the group key, so a video and its manipulated twin stay together.
    per_video = {}
    for row in rows:
        per_video.setdefault(row.group, set()).add(row.split)
    assert all(len(splits) == 1 for splits in per_video.values())
    assert conflicts == []
    assert all((tmp_path / row.path).is_file() for row in rows)


def _write_archive(tmp_path: Path) -> Path:
    """A zip shaped like SuSy: a parquet class plus a loose-file class."""
    import io
    import zipfile

    import pyarrow as pa
    import pyarrow.parquet as pq

    payloads = []
    for seed in range(3):
        buffer = io.BytesIO()
        _image(500 + seed).save(buffer, format="PNG")
        payloads.append(buffer.getvalue())
    table = pa.table({"image": pa.array(payloads, type=pa.binary()),
                      "label": pa.array([1, 1, 1], type=pa.int64())})
    parquet = io.BytesIO()
    pq.write_table(table, parquet)

    png = io.BytesIO()
    _image(900).save(png, format="PNG")
    archive = tmp_path / "corpus.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("train/generator-a/part-00000.parquet", parquet.getvalue())
        # Packaged twice: the loose copies must not be counted again.
        handle.writestr("train/generator-a/loose-0.png", png.getvalue())
        handle.writestr("train/photos/frame-1.png", png.getvalue())
        handle.writestr("train/photos/frame-2.png", png.getvalue())
    return archive


def test_zip_source_reads_parquet_and_loose_members(tmp_path):
    from finetune import zip_source

    archive = zip_source.open_archive(_write_archive(tmp_path))
    names = zip_source.file_members(archive)
    assert zip_source.member_class("train/generator-a/part-00000.parquet") == "generator-a"
    assert "train/generator-a/loose-0.png" in names

    path = zip_source.download_member(
        archive, "train/generator-a/part-00000.parquet", tmp_path, progress=False)
    assert zip_source.parquet_row_count(path) == 3
    picked = list(zip_source.parquet_images(path, indices={0, 2}))
    assert [index for index, _ in picked] == [0, 2]
    assert zip_source.decode(picked[0][1]).size == (48, 32)


def test_collect_zip_maps_classes_and_splits(tmp_path):
    source = {
        "name": "susy", "kind": "zip", "dataset": "org/name",
        "files": {"train": str(_write_archive(tmp_path))},
        "image_column": "image",
        "labels": {
            "generator-a": {"label": "fake", "bucket": "synthetic_art",
                            "key": "gen-a", "split": "test", "limit": 2},
            "photos": {"label": "real", "bucket": "real_photo",
                       "key": "photos", "unique": True, "limit": 1},
        },
    }
    config = {"seed": 5, "ratios": {"train": 0.7, "val": 0.15, "test": 0.15}}
    rows = build_mixture.collect_zip(source, config, tmp_path, 64, 1.0, False)

    fake = [row for row in rows if row.label == 1]
    real = [row for row in rows if row.label == 0]
    # Two rows from the parquet member, and the loose duplicate is not re-read.
    assert len(fake) == 2
    assert len(real) == 1
    assert {row.bucket for row in fake} == {"synthetic_art"}
    assert {row.bucket for row in real} == {"real_photo"}
    # One generator is one disjointness group; unique rows get their own.
    assert {row.group for row in fake} == {"susy:gen-a"}
    assert len({row.group for row in real}) == 1
    assert all(row.group.startswith("susy:") and row.group != "susy:photos" for row in real)
    assert all((tmp_path / row.path).is_file() for row in rows)

    again = build_mixture.collect_zip(source, config, tmp_path, 64, 1.0, False)
    assert sorted(row.path for row in again) == sorted(row.path for row in rows)


def test_collect_hf_unique_keys_split_independently(tmp_path, monkeypatch):
    monkeypatch.setattr(build_mixture, "_iter_hf_rows",
                        lambda *args, **kwargs: iter(_fake_rows(6)))
    source = {
        "name": "coco", "kind": "hf", "dataset": "x/y", "image_column": "image",
        "label_column": "label",
        "labels": {"1": {"label": "real", "bucket": "real_photo", "unique": True, "limit": 6}},
    }
    config = {"seed": 5, "ratios": {"train": 0.7, "val": 0.15, "test": 0.15}}
    rows = build_mixture.collect_hf(source, config, tmp_path, 64, 16, None, 1.0, False)
    assert len(rows) == 6
    assert len({row.group for row in rows}) == 6


def test_collect_hf_wildcard_label_maps_every_row(tmp_path, monkeypatch):
    monkeypatch.setattr(build_mixture, "_iter_hf_rows",
                        lambda *args, **kwargs: iter(_fake_rows(3)))
    source = {
        "name": "artbench", "kind": "hf", "dataset": "x/y", "image_column": "image",
        "label_column": "label", "key_column": "video_id",
        "labels": {"*": {"label": "real", "bucket": "real_art", "limit": 5}},
    }
    config = {"seed": 5, "ratios": {"train": 0.7, "val": 0.15, "test": 0.15}}
    rows = build_mixture.collect_hf(source, config, tmp_path, 64, 16, None, 1.0, False)
    assert len(rows) == 5
    assert all(row.label == 0 and row.bucket == "real_art" for row in rows)


# ---------------------------------------------------------------- folder source

def test_collect_folder_uses_subfolder_labels(tmp_path):
    root = tmp_path / "art"
    (root / "real").mkdir(parents=True)
    (root / "fake").mkdir(parents=True)
    for index in range(3):
        _image(index).resize((40, 40)).save(root / "real" / f"r{index}.png")
        _image(100 + index).resize((40, 40)).save(root / "fake" / f"f{index}.png")
    source = {"name": "mixed", "kind": "folder", "root": str(root), "label": "real",
              "bucket": "real_art", "group_by": "folder"}
    config = {"seed": 5, "ratios": {"train": 0.7, "val": 0.15, "test": 0.15}}
    rows = build_mixture.collect_folder(source, config, tmp_path / "out", 64, 1.0, False)
    assert sum(row.label == 0 for row in rows) == 3
    assert sum(row.label == 1 for row in rows) == 3
    assert len({row.group for row in rows}) == 2  # one group per subfolder


def test_collect_folder_missing_root_warns(tmp_path):
    source = {"name": "gone", "kind": "folder", "root": str(tmp_path / "missing"),
              "label": "real", "bucket": "real_photo"}
    rows = build_mixture.collect_folder(source, {"seed": 1}, tmp_path, 64, 1.0, False)
    assert rows == []


# ---------------------------------------------------------------------- dedupe

def test_dedupe_drops_identical_and_keeps_distinct(tmp_path):
    out = tmp_path
    (out / "library" / "s").mkdir(parents=True)
    base = _image(3).resize((64, 64))
    kept_rows = []
    for name, image in (("a", base), ("b", base.copy()), ("c", _image(999).resize((64, 64)))):
        destination = out / "library" / "s" / f"{name}.png"
        image.save(destination)
        digest, thumb = build_mixture._save(image, destination)
        kept_rows.append(build_mixture.Row(path=f"library/s/{name}.png", label=0,
                                           bucket="real_photo", group=f"g{name}",
                                           source="s", variant="source", split="train",
                                           digest=digest, thumb=thumb))
    kept, report = build_mixture.dedupe(kept_rows, out)
    assert [Path(row.path).name for row in kept] == ["a.png", "c.png"]
    assert report["exact_dropped"] == 1
    assert report["kept"] == 2


def test_dedupe_can_be_disabled(tmp_path):
    rows = [build_mixture.Row(path="p", label=0, bucket="real_photo", group="g",
                              source="s", variant="source", split="train",
                              digest="same", thumb=b"\x00" * 1024) for _ in range(3)]
    kept, report = build_mixture.dedupe(rows, tmp_path, enabled=False)
    assert len(kept) == 3 and report["dropped"] == 0


# ---------------------------------------------------------------- hard negatives

def test_hard_negative_variants_are_real_looking_files(tmp_path):
    variants = hard_negative_variants(_image(11).resize((160, 120)), seed=4)
    assert [name for name, _ in variants] == list(VARIANTS)
    for name, image in variants:
        assert image.mode == "RGB"
        destination = tmp_path / f"{name}.out"
        from finetune.hard_negatives import save_variant
        save_variant(image, name, destination)
        assert destination.stat().st_size > 0


def test_hard_negatives_carry_parent_group_and_label(tmp_path):
    out = tmp_path
    source_image = _image(21).resize((128, 96))
    destination = out / "library" / "real" / "one.png"
    destination.parent.mkdir(parents=True)
    source_image.save(destination)
    row = build_mixture.Row(path="library/real/one.png", label=0, bucket="real_art",
                            group="artist-1", source="real", variant="source",
                            split="val", digest="abcdef0123456789", thumb=b"\x00" * 1024)
    produced = build_mixture.add_hard_negatives([row], out, max_per_bucket=1, seed=1,
                                                variants=("graded", "jpeg_heavy"), weight=0.5)
    assert len(produced) == 2
    assert all(item.label == 0 for item in produced)
    assert all(item.group == "artist-1" and item.split == "val" for item in produced)
    assert all(item.weight == 0.5 for item in produced)
    assert all((out / item.path).is_file() for item in produced)


# --------------------------------------------------------------------- dataset

def test_mixture_dataset_returns_nine_channels(tmp_path):
    manifest = tmp_path / "train.csv"
    _image(1).resize((80, 60)).save(tmp_path / "a.png")
    _image(2).resize((80, 60)).save(tmp_path / "b.png")
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=build_mixture.MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerow({"path": "a.png", "label": 0, "bucket": "real_photo", "group": "g1",
                         "source": "s", "variant": "source", "split": "train", "weight": 1.0})
        writer.writerow({"path": "b.png", "label": 1, "bucket": "synthetic_art", "group": "g2",
                         "source": "s", "variant": "graded", "split": "train", "weight": 0.5})
    dataset = OracleMixtureDataset(manifest, image_size=64, input_mode="hybrid", training=True)
    features, label, weight = dataset[0]
    assert features.shape == (9, 64, 64)
    assert int(label) == 0 and float(weight) == pytest.approx(1.0)
    rgb = features[:3]
    assert float(rgb.min()) >= 0.0 and float(rgb.max()) <= 1.0
    assert dataset.row_info()[1]["variant"] == "graded"


def test_mixture_dataset_skips_missing_image(tmp_path):
    manifest = tmp_path / "train.csv"
    _image(3).resize((40, 40)).save(tmp_path / "here.png")
    manifest.write_text(
        "path,label,bucket\ngone.png,0,real_photo\nhere.png,1,synthetic_art\n",
        encoding="utf-8")
    dataset = OracleMixtureDataset(manifest, image_size=64)
    assert len(dataset) == 1
    assert dataset.samples[0][0].name == "here.png"
    # row_info must stay aligned with the rows that survived the skip
    assert dataset.row_info()[0]["bucket"] == "synthetic_art"


def test_mixture_dataset_rejects_all_missing(tmp_path):
    manifest = tmp_path / "train.csv"
    manifest.write_text("path,label,bucket\ngone.png,0,real_photo\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No usable rows"):
        OracleMixtureDataset(manifest)


# --------------------------------------------------------------------- metrics

def test_select_threshold_respects_false_positive_budget():
    labels = np.array([0] * 50 + [1] * 50)
    probabilities = np.concatenate([np.linspace(0.0, 0.4, 50), np.linspace(0.5, 0.99, 50)])
    chosen = metrics.select_threshold(labels, probabilities, "fpr", 0.10)
    metrics_at_threshold = metrics.binary_metrics(labels, probabilities, chosen["threshold"])
    assert metrics_at_threshold["false_positive_rate_real"] <= 0.10
    assert metrics_at_threshold["true_positive_rate_fake"] > 0.9


def test_select_threshold_youden_balances_both_errors():
    labels = np.array([0] * 50 + [1] * 50)
    probabilities = np.concatenate([np.linspace(0.0, 0.45, 50), np.linspace(0.55, 1.0, 50)])
    chosen = metrics.select_threshold(labels, probabilities, "youden")
    assert 0.45 < chosen["threshold"] <= 0.55


def test_summarise_handles_single_class_buckets():
    buckets = ["synthetic_art", "synthetic_art", "real_photo", "real_photo"]
    labels = np.array([1, 1, 0, 0])
    probabilities = np.array([0.9, 0.8, 0.1, 0.2])
    report = metrics.summarise(buckets, labels, probabilities, 0.5)
    assert report["buckets"]["synthetic_art"]["roc_auc"] is None
    assert report["buckets"]["synthetic_art"]["true_positive_rate_fake"] == 1.0
    assert report["buckets"]["real_photo"]["false_positive_rate_real"] == 0.0
    # One-class buckets are ranked against the pooled opposite class.
    assert report["bucket_discrimination"]["synthetic_art"]["auc"] == 1.0
    assert report["macro_bucket_auc"] == 1.0
    assert report["report_groups"]["3_synthetic_artwork"]["n"] == 2


def test_sampling_weights_balance_buckets_and_classes():
    from finetune.train_finetune import sampling_weights
    info = ([{"bucket": "ffpp", "label": 0, "weight": 1.0}] * 90
            + [{"bucket": "ffpp", "label": 1, "weight": 1.0}] * 10
            + [{"bucket": "real_art", "label": 0, "weight": 1.0}] * 4)
    weights = sampling_weights(info, {"ffpp": 1.0, "real_art": 1.0}, class_balance=True)
    ffpp_real = float(weights[:90].sum())
    ffpp_fake = float(weights[90:100].sum())
    real_art = float(weights[100:].sum())
    assert ffpp_real == pytest.approx(ffpp_fake, rel=1e-6)
    # Weight applies per bucket and class, and ffpp contributes both classes.
    assert ffpp_real + ffpp_fake == pytest.approx(2 * real_art, rel=1e-6)
