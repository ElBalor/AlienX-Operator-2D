"""Train and evaluate the image-level Oracle on pre-split CSV manifests."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from torch import nn
from torch.utils.data import DataLoader

from oracle import build_model
from oracle.data import OracleImageDataset


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def predict(model, loader, device):
    model.eval()
    labels, probabilities = [], []
    with torch.no_grad():
        for features, target, _ in loader:
            logits = model(features.to(device, non_blocking=True))
            labels.extend(target.tolist())
            probabilities.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())
    return np.asarray(labels, dtype=np.int64), np.asarray(probabilities, dtype=np.float64)


def choose_threshold(labels, probs):
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], probs)))
    scored = [(balanced_accuracy_score(labels, probs >= t), -abs(t - 0.5), float(t))
              for t in candidates]
    return max(scored)[2]


def metrics(labels, probs, threshold):
    pred = (probs >= threshold).astype(np.int64)
    return {
        "n": int(len(labels)),
        "roc_auc": float(roc_auc_score(labels, probs)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, pred)),
        "precision_fake": float(precision_score(labels, pred, zero_division=0)),
        "recall_fake": float(recall_score(labels, pred, zero_division=0)),
        "f1_fake": float(f1_score(labels, pred, zero_division=0)),
        "confusion_matrix_real_fake": confusion_matrix(labels, pred, labels=[0, 1]).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--val", required=True, type=Path)
    parser.add_argument("--test", type=Path, help="Optional untouched final test manifest")
    parser.add_argument("--output", type=Path, default=Path("runs/oracle-image-v1"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--grid-size", type=int, default=None)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--input-mode", choices=("forensic", "rgb", "hybrid"), default=None)
    parser.add_argument("--architecture", choices=("legacy", "hybrid"), default="legacy")
    parser.add_argument("--pretrained-backbone", action=argparse.BooleanOptionalAction,
                        default=True, help="Use ImageNet initialization for the hybrid RGB branch")
    parser.add_argument("--spatial-encoder", choices=("isn", "none"), default="isn")
    parser.add_argument("--attention", choices=("complex", "real", "none"), default="complex")
    parser.add_argument("--pooling", choices=("attention", "mean"), default="attention")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--backbone-lr", type=float, default=3e-5,
                        help="Learning rate for pretrained RGB weights in hybrid mode")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.input_mode is None:
        args.input_mode = "hybrid" if args.architecture == "hybrid" else "forensic"
    if args.grid_size is None:
        args.grid_size = 14 if args.architecture == "hybrid" else 24
    if args.architecture == "hybrid" and args.input_mode != "hybrid":
        parser.error("--architecture hybrid requires --input-mode hybrid")
    if args.architecture == "legacy" and args.input_mode == "hybrid":
        parser.error("--input-mode hybrid requires --architecture hybrid")
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error("epochs, batch-size, and patience must be positive")
    if args.lr <= 0 or args.backbone_lr <= 0:
        parser.error("learning rates must be positive")
    seed_everything(args.seed)
    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    args.output.mkdir(parents=True, exist_ok=True)

    train_ds = OracleImageDataset(args.train, args.image_size, training=True,
                                  input_mode=args.input_mode)
    val_ds = OracleImageDataset(args.val, args.image_size, training=False,
                                input_mode=args.input_mode)
    test_ds = (OracleImageDataset(args.test, args.image_size, training=False,
                                  input_mode=args.input_mode) if args.test else None)
    if len({label for _, label in train_ds.samples}) != 2 or len({label for _, label in val_ds.samples}) != 2:
        parser.error("train and validation manifests must each contain real and fake examples")
    if test_ds is not None and len({label for _, label in test_ds.samples}) != 2:
        parser.error("test manifest must contain real and fake examples for ROC-AUC")
    generator = torch.Generator().manual_seed(args.seed)
    loader_args = {"batch_size": args.batch_size, "num_workers": args.workers,
                   "pin_memory": device.type == "cuda", "persistent_workers": args.workers > 0}
    train_loader = DataLoader(train_ds, shuffle=True, generator=generator, **loader_args)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_args)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_args) if test_ds else None

    model = build_model(vars(args), load_pretrained=(args.architecture == "hybrid"
                                                     and args.pretrained_backbone)).to(device)
    counts = np.bincount([label for _, label in train_ds.samples], minlength=2)
    class_weights = torch.tensor(len(train_ds) / (2.0 * np.maximum(counts, 1)),
                                 dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    parameter_groups = (model.parameter_groups(args.lr, args.backbone_lr)
                        if args.architecture == "hybrid" else model.parameters())
    optimizer = torch.optim.AdamW(parameter_groups, lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs,
        eta_min=0.0 if args.architecture == "hybrid" else args.lr * 0.05)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()}
    config.update({"device": str(device), "label_map": {"real": 0, "fake": 1},
                   "feature_order": (["rgb", "highpass", "dct_energy", "local_variance",
                                      "red_green", "blue_green", "jpeg_ela"]
                                     if args.input_mode == "hybrid" else
                                     (["highpass", "dct_energy", "local_variance",
                                       "red_green", "blue_green", "jpeg_ela"]
                                      if args.input_mode == "forensic" else ["rgb"])),
                   "manifest_sha256": {
                       name: hashlib.sha256(path.read_bytes()).hexdigest()
                       for name, path in (("train", args.train), ("val", args.val),
                                          ("test", args.test)) if path is not None
                   },
                   "torch_version": torch.__version__,
                   "numpy_version": np.__version__})
    (args.output / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    best_auc, stale_epochs = -1.0, 0
    history_path = args.output / "history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=["epoch", "train_loss", "train_accuracy", "val_auc",
                                                       "val_balanced_accuracy", "lr", "seconds"])
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            start = time.time()
            model.train()
            loss_sum, seen, correct = 0.0, 0, 0
            for features, target, _ in train_loader:
                features, target = features.to(device, non_blocking=True), target.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(features)
                loss = criterion(logits, target)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                correct += int((logits.detach().argmax(dim=1) == target).sum().item())
                loss_sum += loss.item() * len(target)
                seen += len(target)
            scheduler.step()
            y_val, p_val = predict(model, val_loader, device)
            val_auc = float(roc_auc_score(y_val, p_val))
            threshold = choose_threshold(y_val, p_val)
            val_metrics = metrics(y_val, p_val, threshold)
            row = {"epoch": epoch, "train_loss": loss_sum / max(seen, 1),
                   "train_accuracy": correct / max(seen, 1),
                   "val_auc": val_auc, "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                   "lr": scheduler.get_last_lr()[0], "seconds": time.time() - start}
            writer.writerow(row)
            log_file.flush()
            print(f"epoch {epoch:03d}/{args.epochs} loss={row['train_loss']:.4f} "
                  f"train_acc={row['train_accuracy']:.4f} "
                  f"val_auc={val_auc:.4f} val_bacc={val_metrics['balanced_accuracy']:.4f} "
                  f"({row['seconds']:.1f}s)")
            if val_auc > best_auc:
                best_auc, stale_epochs = val_auc, 0
                torch.save({"model": model.state_dict(), "config": config,
                            "validation_threshold": threshold, "epoch": epoch},
                           args.output / "best.pt")
                (args.output / "validation_metrics.json").write_text(
                    json.dumps(val_metrics, indent=2), encoding="utf-8")
            else:
                stale_epochs += 1
                if stale_epochs >= args.patience:
                    print(f"early stopping after {args.patience} epochs without validation AUC improvement")
                    break

    checkpoint = torch.load(args.output / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    if test_loader is not None:
        y_test, p_test = predict(model, test_loader, device)
        test_metrics = metrics(y_test, p_test, checkpoint["validation_threshold"])
        (args.output / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
        print(f"test_auc={test_metrics['roc_auc']:.4f} test_bacc={test_metrics['balanced_accuracy']:.4f}")
    print(f"Best checkpoint: {args.output / 'best.pt'}")


if __name__ == "__main__":
    main()
