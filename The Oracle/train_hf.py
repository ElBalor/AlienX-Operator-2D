"""Train Oracle directly from a Hugging Face image dataset in streaming mode.

The Hub repository must expose group-disjoint train/validation/test splits
whose rows each contain one frame/image and a binary label.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from torch import nn
from torch.utils.data import DataLoader

from oracle import build_model
from oracle.hf_data import HFOracleStream


def load_stream(dataset_id, config, split, token, **kwargs):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install requirements.txt, including datasets, for Hub streaming") from exc
    source = load_dataset(dataset_id, name=config, split=split,
                          streaming=True, token=token)
    missing = {kwargs["image_column"], kwargs["label_column"]} - set(source.column_names)
    if missing:
        raise ValueError(f"Hub split {split!r} is missing columns: {sorted(missing)}")
    # Keep encoded JPEG bytes in the streaming shuffle buffer. Decoding to PIL
    # before shuffling can multiply buffer memory by orders of magnitude.
    source = source.decode(False)
    return HFOracleStream(source, **kwargs)


def evaluate(model, loader, device, max_examples, threshold=None):
    model.eval()
    labels, probabilities = [], []
    with torch.no_grad():
        for features, target in loader:
            remaining = max_examples - len(labels)
            if remaining <= 0:
                break
            features, target = features[:remaining], target[:remaining]
            logits = model(features.to(device, non_blocking=True))
            labels.extend(target.tolist())
            probabilities.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())
    labels = torch.tensor(labels, dtype=torch.long).numpy()
    probabilities = torch.tensor(probabilities, dtype=torch.float64).numpy()
    if len(set(labels.tolist())) != 2:
        raise ValueError("Stream evaluation sample must include both classes; increase --max-eval-examples")
    if threshold is None:
        thresholds = sorted(set([0.0, 0.5, 1.0, *probabilities.tolist()]))
        threshold = max(thresholds, key=lambda t: (balanced_accuracy_score(labels, probabilities >= t),
                                                    -abs(t - 0.5)))
    pred = probabilities >= threshold
    real_mask, fake_mask = labels == 0, labels == 1
    result = {
        "n": int(len(labels)), "roc_auc": float(roc_auc_score(labels, probabilities)),
        "roc_auc_if_flipped": float(roc_auc_score(labels, 1.0 - probabilities)),
        "real_examples": int(real_mask.sum()), "fake_examples": int(fake_mask.sum()),
        "mean_fake_probability_on_real": float(probabilities[real_mask].mean()),
        "mean_fake_probability_on_fake": float(probabilities[fake_mask].mean()),
        "predicted_fake_fraction": float(pred.mean()),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, pred)),
        "precision_fake": float(precision_score(labels, pred, zero_division=0)),
        "recall_fake": float(recall_score(labels, pred, zero_division=0)),
        "f1_fake": float(f1_score(labels, pred, zero_division=0)),
        "confusion_matrix_real_fake": confusion_matrix(labels, pred, labels=[0, 1]).tolist(),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Hugging Face dataset repo ID")
    parser.add_argument("--config", default=None, help="Optional dataset configuration name")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="validation")
    parser.add_argument("--test-split", default=None, help="Optional final test split")
    parser.add_argument("--image-column", default="image")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--real-label", default="0")
    parser.add_argument("--fake-label", default="1")
    parser.add_argument("--token", default=None, help="HF token; prefer `hf auth login` over command-line secrets")
    parser.add_argument("--output", type=Path, default=Path("runs/oracle-hf-stream"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--steps-per-epoch", type=int, required=True)
    parser.add_argument("--max-eval-examples", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--balanced-samples-per-class", type=int, default=10_000,
                        help="Maximum compressed examples kept per class by one-pass reservoir sampling")
    parser.add_argument("--eval-shuffle-buffer", type=int, default=50_000,
                        help="Validation/test shuffle buffer; fixed seed keeps the sampled evaluation set stable")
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
    parser.add_argument("--class-weight-real", type=float, default=1.0)
    parser.add_argument("--class-weight-fake", type=float, default=1.0)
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
    if min(args.epochs, args.steps_per_epoch, args.max_eval_examples,
           args.batch_size, args.balanced_samples_per_class,
           args.eval_shuffle_buffer) < 1:
        parser.error("epochs, steps, eval examples, batch size, and sample buffers must be positive")
    if args.workers != 0:
        parser.error("Balanced streaming reservoir sampling currently requires --workers 0")
    if args.class_weight_real <= 0 or args.class_weight_fake <= 0:
        parser.error("class weights must be positive")
    if args.lr <= 0 or args.backbone_lr <= 0:
        parser.error("learning rates must be positive")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    args.output.mkdir(parents=True, exist_ok=True)
    stream_options = dict(image_column=args.image_column, label_column=args.label_column,
                          image_size=args.image_size, input_mode=args.input_mode,
                          real_label=args.real_label, fake_label=args.fake_label)
    base = dict(dataset_id=args.dataset, config=args.config, token=args.token)
    train_ds = load_stream(**base, split=args.train_split, **stream_options,
                           training=True, seed=args.seed,
                           balanced_samples_per_class=args.balanced_samples_per_class)
    val_ds = load_stream(**base, split=args.val_split, **stream_options, training=False,
                         seed=args.seed, shuffle=True,
                         shuffle_buffer=args.eval_shuffle_buffer)
    # Use a deterministic randomized test sample without augmentations.
    test_ds = (load_stream(**base, split=args.test_split, **stream_options,
                           training=False, seed=args.seed,
                           shuffle=True, shuffle_buffer=args.eval_shuffle_buffer)
               if args.test_split else None)
    loader_args = {"batch_size": args.batch_size, "num_workers": args.workers,
                   "pin_memory": device.type == "cuda", "persistent_workers": args.workers > 0}
    train_loader = DataLoader(train_ds, **loader_args)
    val_loader = DataLoader(val_ds, **loader_args)
    test_loader = DataLoader(test_ds, **loader_args) if test_ds is not None else None

    model = build_model(vars(args), load_pretrained=(args.architecture == "hybrid"
                                                     and args.pretrained_backbone)).to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(
        [args.class_weight_real, args.class_weight_fake], dtype=torch.float32, device=device))
    parameter_groups = (model.parameter_groups(args.lr, args.backbone_lr)
                        if args.architecture == "hybrid" else model.parameters())
    optimizer = torch.optim.AdamW(parameter_groups, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs,
        eta_min=0.0 if args.architecture == "hybrid" else args.lr * 0.05)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.pop("token", None)  # Never write credentials into run artifacts.
    config.update({"device": str(device), "streaming": True,
                   "dataset_fingerprint": hashlib.sha256(
                       f"{args.dataset}|{args.config}|{args.train_split}|{args.val_split}|{args.test_split}".encode()
                   ).hexdigest()})
    (args.output / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    history_path = args.output / "history.csv"
    best_auc, stale, patience = -1.0, 0, 4
    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "train_accuracy", "train_real",
                                               "train_fake", "val_auc",
                                               "val_balanced_accuracy", "lr", "seconds"])
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            model.train()
            start, loss_sum, seen, steps, correct = time.time(), 0.0, 0, 0, 0
            train_counts = torch.zeros(2, dtype=torch.long)
            for features, target in train_loader:
                features, target = features.to(device, non_blocking=True), target.to(device, non_blocking=True)
                train_counts += torch.bincount(target.detach().cpu(), minlength=2)
                optimizer.zero_grad(set_to_none=True)
                logits = model(features)
                loss = criterion(logits, target)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                correct += int((logits.detach().argmax(dim=1) == target).sum().item())
                steps += 1
                loss_sum += loss.item() * len(target)
                seen += len(target)
                if steps >= args.steps_per_epoch:
                    break
            if steps == 0:
                raise RuntimeError("The training stream yielded no examples")
            if steps < args.steps_per_epoch:
                raise RuntimeError(f"Training stream ended after {steps} steps; reduce --steps-per-epoch")
            if (train_counts == 0).any():
                raise RuntimeError(
                    "This training epoch saw only one class "
                    f"(real={int(train_counts[0])}, fake={int(train_counts[1])}). "
                    "Check --real-label and --fake-label against the Hub schema. No checkpoint was saved."
                )
            scheduler.step()
            val = evaluate(model, val_loader, device, args.max_eval_examples)
            row = {"epoch": epoch, "train_loss": loss_sum / max(seen, 1),
                   "train_accuracy": correct / max(seen, 1),
                   "train_real": int(train_counts[0]), "train_fake": int(train_counts[1]),
                   "val_auc": val["roc_auc"], "val_balanced_accuracy": val["balanced_accuracy"],
                   "lr": scheduler.get_last_lr()[0], "seconds": time.time() - start}
            writer.writerow(row)
            f.flush()
            print(f"epoch {epoch:03d}/{args.epochs} loss={row['train_loss']:.4f} "
                  f"train_acc={row['train_accuracy']:.4f} "
                  f"train_real={row['train_real']} train_fake={row['train_fake']} "
                  f"val_auc={row['val_auc']:.4f} val_bacc={row['val_balanced_accuracy']:.4f} "
                  f"val_p(fake|real)={val['mean_fake_probability_on_real']:.3f} "
                  f"val_p(fake|fake)={val['mean_fake_probability_on_fake']:.3f} "
                  f"({row['seconds']:.1f}s)")
            if val["roc_auc"] < 0.5:
                print(f"WARNING: validation scores rank in the wrong direction; "
                      f"flipped_auc={val['roc_auc_if_flipped']:.4f}. Check labels and split alignment.")
            if val["roc_auc"] > best_auc:
                best_auc, stale = val["roc_auc"], 0
                torch.save({"model": model.state_dict(), "config": config,
                            "validation_threshold": val["threshold"], "epoch": epoch},
                           args.output / "best.pt")
                (args.output / "validation_metrics.json").write_text(json.dumps(val, indent=2), encoding="utf-8")
            else:
                stale += 1
                if stale >= patience:
                    break
    if test_loader is not None:
        checkpoint = torch.load(args.output / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        test = evaluate(model, test_loader, device, args.max_eval_examples,
                        threshold=checkpoint["validation_threshold"])
        test["threshold_from_validation"] = checkpoint["validation_threshold"]
        (args.output / "test_metrics.json").write_text(json.dumps(test, indent=2), encoding="utf-8")
    print(f"Best checkpoint: {args.output / 'best.pt'}")


if __name__ == "__main__":
    main()
