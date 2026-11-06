"""Evaluate a saved Oracle checkpoint on an untouched manifest.

The decision threshold is loaded from the checkpoint's validation run. This
script never fits a threshold or changes model weights on the supplied set.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader

from oracle import build_model
from oracle.data import OracleImageDataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("evaluation"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = checkpoint["config"]
    model = build_model(config, load_pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    dataset = OracleImageDataset(args.manifest, int(config["image_size"]), training=False,
                                 input_mode=config["input_mode"])
    if len({label for _, label in dataset.samples}) != 2:
        parser.error("evaluation manifest must contain real and fake examples for ROC-AUC")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == "cuda",
                        persistent_workers=args.workers > 0)

    labels, probs, paths = [], [], []
    model.eval()
    with torch.no_grad():
        for features, target, batch_paths in loader:
            logits = model(features.to(device, non_blocking=True))
            labels.extend(target.tolist())
            probs.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())
            paths.extend(batch_paths)
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    threshold = float(checkpoint["validation_threshold"])
    pred = (p >= threshold).astype(np.int64)
    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "manifest": str(args.manifest.resolve()),
        "n": len(y),
        "threshold_from_validation": threshold,
        "roc_auc": float(roc_auc_score(y, p)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision_fake": float(precision_score(y, pred, zero_division=0)),
        "recall_fake": float(recall_score(y, pred, zero_division=0)),
        "f1_fake": float(f1_score(y, pred, zero_division=0)),
        "confusion_matrix_real_fake": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    predictions_path = args.output.with_name(args.output.stem + "_predictions.csv")
    with predictions_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "fake_probability", "prediction"])
        writer.writeheader()
        writer.writerows({"path": path, "label": int(label),
                          "fake_probability": float(prob), "prediction": int(guess)}
                         for path, label, prob, guess in zip(paths, y, p, pred))
    print(json.dumps(result, indent=2))
    print(f"Predictions: {predictions_path}")


if __name__ == "__main__":
    main()
