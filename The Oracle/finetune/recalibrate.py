"""Recalibrate the threshold on the mixed validation set and score each bucket.

The old checkpoint's cutoff was chosen on FF++ frames. Once the domain changes,
that number no longer means the same thing, so it is re-chosen here on the
mixed validation mixture and then frozen for the test pass. Test manifests are
never used for fitting or for threshold choice.

Reports cover the four protocol buckets separately (FF++ manipulations,
synthetic portraits, synthetic artwork, real photographs/artwork), plus
Photoshop edits, and split hard negatives out so it is visible whether
compression, grading and resizing still drive the score.

Example:

    python finetune/recalibrate.py \
      --checkpoint data/runs/oracle-finetune-v1/best.pt \
      --val data/mixture/val.csv \
      --test data/mixture/test.csv \
      --output data/runs/oracle-finetune-v1/calibration
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # Allow `python finetune/recalibrate.py`.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

# sklearn (which loads pandas) must come before torch on some Windows builds,
# where the reverse order corrupts the heap at import time.
from finetune.metrics import binary_metrics, select_threshold, summarise  # noqa: E402

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from oracle import build_model  # noqa: E402
from finetune.dataset import OracleMixtureDataset  # noqa: E402


def evaluate_manifest(model, manifest: Path, image_size: int, device, batch_size: int,
                      workers: int) -> tuple[dict, np.ndarray, np.ndarray]:
    dataset = OracleMixtureDataset(manifest, image_size=image_size, input_mode="hybrid")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
                        pin_memory=device.type == "cuda")
    info = dataset.row_info()
    model.eval()
    labels, probabilities = [], []
    with torch.inference_mode():
        for features, target, _ in loader:
            features = features.to(device, non_blocking=True)
            logits = model(features)
            probabilities.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())
            labels.extend(target.tolist())
    return info, np.asarray(labels, dtype=np.int64), np.asarray(probabilities, dtype=np.float64)


def variant_report(info: list[dict], labels: np.ndarray, probabilities: np.ndarray,
                   threshold: float) -> dict:
    result = {}
    variants = sorted({row["variant"] for row in info if row["variant"] not in {"", "source"}})
    for variant in variants:
        mask = np.array([row["variant"] == variant for row in info])
        if mask.any():
            result[variant] = binary_metrics(labels[mask], probabilities[mask], threshold)
    mask = np.array([row["variant"] in {"", "source"} for row in info])
    if mask.any():
        result["source_images"] = binary_metrics(labels[mask], probabilities[mask], threshold)
    return result


def _fmt(value, width: int) -> str:
    return f"{value:.3f}".rjust(width) if value is not None else "n/a".rjust(width)


def print_table(title: str, metrics: dict) -> None:
    print(f"\n{title}")
    print(f"{'group':<28}{'n':>7}{'auc':>8}{'bacc':>8}{'fpr_real':>10}{'tpr_fake':>10}")
    for name, entry in metrics.items():
        print(f"{name:<28}{entry['n']:>7}{_fmt(entry.get('roc_auc'), 8)}"
              f"{_fmt(entry.get('balanced_accuracy'), 8)}"
              f"{_fmt(entry.get('false_positive_rate_real'), 10)}"
              f"{_fmt(entry.get('true_positive_rate_fake'), 10)}")


def print_discrimination(title: str, report: dict) -> None:
    print(f"\n{title}")
    print(f"{'group':<28}{'n':>7}{'real':>7}{'fake':>7}{'auc':>8}  basis")
    for name, entry in report.items():
        auc = entry.get("auc")
        print(f"{name:<28}{entry['n']:>7}{entry['real']:>7}{entry['fake']:>7}"
              f"{('%.3f' % auc) if auc is not None else 'n/a':>8}  {entry['basis']}")


def write_csv(path: Path, val_report: dict, test_report: dict | None) -> None:
    rows = []
    for split, report in (("val", val_report), ("test", test_report)):
        if report is None:
            continue
        for name, entry in report["report_groups"].items():
            rows.append({"split": split, "group": name, "buckets": "|".join(entry["buckets"]),
                         "n": entry["n"], "roc_auc": entry.get("roc_auc"),
                         "balanced_accuracy": entry.get("balanced_accuracy"),
                         "false_positive_rate_real": entry.get("false_positive_rate_real"),
                         "true_positive_rate_fake": entry.get("true_positive_rate_fake"),
                         "mean_fake_probability_on_real": entry.get("mean_fake_probability_on_real"),
                         "mean_fake_probability_on_fake": entry.get("mean_fake_probability_on_fake")})
        for name, entry in report["buckets"].items():
            rows.append({"split": split, "group": f"bucket:{name}", "buckets": name,
                         "n": entry["n"], "roc_auc": entry.get("roc_auc"),
                         "balanced_accuracy": entry.get("balanced_accuracy"),
                         "false_positive_rate_real": entry.get("false_positive_rate_real"),
                         "true_positive_rate_fake": entry.get("true_positive_rate_fake"),
                         "mean_fake_probability_on_real": entry.get("mean_fake_probability_on_real"),
                         "mean_fake_probability_on_fake": entry.get("mean_fake_probability_on_fake")})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--val", required=True, type=Path, help="Mixed validation manifest")
    parser.add_argument("--test", type=Path, default=None, help="Untouched mixed test manifest")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--criterion", choices=("fpr", "youden"), default="fpr")
    parser.add_argument("--max-fpr", type=float, default=0.10,
                        help="Largest acceptable fraction of real images flagged fake")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--save-checkpoint", type=Path, default=None,
                        help="Write the recalibrated checkpoint here (default: <output>/best.calibrated.pt)")
    args = parser.parse_args()
    if not 0.0 < args.max_fpr <= 1.0:
        parser.error("--max-fpr must be in (0, 1]")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = checkpoint["config"]
    image_size = int(config.get("image_size", 224))
    model = build_model(config, load_pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    print(f"Checkpoint: {args.checkpoint} (epoch {checkpoint.get('epoch')})", flush=True)

    val_info, val_labels, val_probabilities = evaluate_manifest(
        model, args.val, image_size, device, args.batch_size, args.workers)
    calibration = select_threshold(val_labels, val_probabilities, args.criterion, args.max_fpr)
    threshold = calibration["threshold"]
    print(f"Recalibrated threshold: {threshold:.6f} "
          f"(criterion={args.criterion}, max_fpr={args.max_fpr:.2f}) - chose "
          f"TPR={calibration['validation_tpr_fake']:.3f} at "
          f"FPR={calibration['validation_fpr_real']:.3f} on {len(val_labels):,} validation images",
          flush=True)

    val_buckets = [row["bucket"] for row in val_info]
    val_report = summarise(val_buckets, val_labels, val_probabilities, threshold)
    val_report["variants"] = variant_report(val_info, val_labels, val_probabilities, threshold)
    test_report = None
    if args.test:
        test_info, test_labels, test_probabilities = evaluate_manifest(
            model, args.test, image_size, device, args.batch_size, args.workers)
        test_buckets = [row["bucket"] for row in test_info]
        test_report = summarise(test_buckets, test_labels, test_probabilities, threshold)
        test_report["variants"] = variant_report(test_info, test_labels, test_probabilities, threshold)

    args.output.mkdir(parents=True, exist_ok=True)
    payload = {"checkpoint": str(args.checkpoint), "checkpoint_epoch": checkpoint.get("epoch"),
               "calibration": calibration, "validation": val_report}
    if test_report is not None:
        payload["test"] = test_report
        payload["warning"] = ("Test rows were read once, after the threshold was fixed on validation. "
                              "They are only a held-out result if their generators, artists and source "
                              "videos never appear in train or val.")
    (args.output / "calibration.json").write_text(json.dumps(payload, indent=2, sort_keys=True),
                                                 encoding="utf-8")
    if test_report is not None:
        (args.output / "test_metrics.json").write_text(
            json.dumps(test_report, indent=2, sort_keys=True), encoding="utf-8")

    save_path = args.save_checkpoint or (args.output / "best.calibrated.pt")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    calibrated = dict(checkpoint)
    calibrated.update({"validation_threshold": float(threshold),
                       "threshold_calibration": calibration,
                       "calibration_source": str(args.val),
                       "val_metrics_calibrated": val_report})
    if test_report is not None:
        calibrated["test_metrics_calibrated"] = test_report
    torch.save(calibrated, save_path)

    print_table("Validation (threshold fixed here)", val_report["report_groups"])
    print_discrimination("Validation per-bucket ranking", val_report["report_discrimination"])
    print_table("Validation buckets", val_report["buckets"])
    if test_report is not None:
        print_table("Test - primary result", test_report["report_groups"])
        print_discrimination("Test per-bucket ranking", test_report["report_discrimination"])
        print_table("Test buckets", test_report["buckets"])
        print_table("Test hard negatives", test_report["variants"])
        write_csv(args.output / "bucket_metrics.csv", val_report, test_report)
    else:
        write_csv(args.output / "bucket_metrics.csv", val_report, None)
    print(f"\nCalibrated checkpoint: {save_path}")
    print(f"Report: {args.output / 'calibration.json'}")
    if test_report is not None:
        print(f"Test metrics: {args.output / 'test_metrics.json'}")


if __name__ == "__main__":
    main()
