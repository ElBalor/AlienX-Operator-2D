"""Evaluate a saved Oracle-VA checkpoint without fitting thresholds or weights."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import PairedAVDataset, read_manifest
from .engine import HEADS, summarize
from .model import OracleVAModel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", default="test", choices=("validation", "test"))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.workers + 1) < 1:
        parser.error("batch-size must be positive and workers cannot be negative")
    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if checkpoint.get("model_type") != "oracle_va_from_scratch":
        parser.error("checkpoint is not an Oracle-VA checkpoint")
    model = OracleVAModel(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    data_config = checkpoint["data_config"]
    rows = read_manifest(args.manifest)
    dataset = PairedAVDataset(
        rows, args.split, frames=int(data_config["frames"]),
        image_size=int(data_config["image_size"]),
        clip_seconds=float(data_config["clip_seconds"]),
        sample_rate=int(data_config["sample_rate"]), seed=int(checkpoint.get("seed", 42)),
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == "cuda",
                        persistent_workers=False)
    amp = device.type == "cuda" and not args.no_amp
    model.eval()
    labels = {head: [] for head in HEADS}
    probabilities = {head: [] for head in HEADS}
    prediction_rows = []
    grouped = defaultdict(lambda: {head: {"labels": [], "scores": []} for head in HEADS})
    with torch.inference_mode():
        for batch in loader:
            video = batch["video"].to(device, non_blocking=True)
            audio = batch["audio"].to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                logits = model(video=video, audio=audio)
            probs = {head: torch.sigmoid(logits[f"{head}_logit"].float()).cpu().numpy()
                     for head in HEADS}
            batch_labels = {head: batch[f"{head}_label"].numpy().astype(np.int64)
                            for head in HEADS}
            count = len(batch["generator"])
            for i in range(count):
                generator = batch["generator"][i]
                prediction = {
                    "video_path": batch["video_path"][i],
                    "audio_path": batch["audio_path"][i],
                    "source_group": batch["source_group"][i],
                    "identity_group": batch["identity_group"][i],
                    "generator": generator,
                }
                for head in HEADS:
                    score = float(probs[head][i])
                    target = int(batch_labels[head][i])
                    labels[head].append(target)
                    probabilities[head].append(score)
                    prediction[f"{head}_label"] = target
                    prediction[f"{head}_prob_fake"] = score
                    prediction[f"{head}_prediction"] = int(
                        score >= float(checkpoint["validation_thresholds"][head])
                    )
                    grouped[generator][head]["labels"].append(target)
                    grouped[generator][head]["scores"].append(score)
                prediction_rows.append(prediction)

    thresholds = checkpoint["validation_thresholds"]
    head_metrics = {
        head: summarize(np.asarray(labels[head]), np.asarray(probabilities[head]),
                        float(thresholds[head])) for head in HEADS
    }
    by_generator = {}
    for generator, data in grouped.items():
        by_generator[generator] = {}
        for head in HEADS:
            y = np.asarray(data[head]["labels"], dtype=np.int64)
            p = np.asarray(data[head]["scores"], dtype=np.float64)
            pred = p >= float(thresholds[head])
            reals, fakes = int((y == 0).sum()), int((y == 1).sum())
            by_generator[generator][head] = {
                "n": int(y.size), "real": reals, "fake": fakes,
                "false_positive_rate": (float(pred[y == 0].mean()) if reals else None),
                "fake_recall": (float(pred[y == 1].mean()) if fakes else None),
                "mean_fake_probability": float(p.mean()),
            }

    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "manifest": str(args.manifest.resolve()),
        "split": args.split,
        "n": len(dataset),
        "thresholds_from_validation": thresholds,
        "heads": head_metrics,
        "by_generator": by_generator,
        "warning": "Thresholds were selected on validation. Do not tune them on the test split.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    prediction_file = args.output.with_name(args.output.stem + "_predictions.csv")
    with prediction_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(prediction_rows)
    print(json.dumps(result, indent=2))
    print(f"Saved metrics: {args.output}\nSaved predictions: {prediction_file}")


if __name__ == "__main__":
    main()
