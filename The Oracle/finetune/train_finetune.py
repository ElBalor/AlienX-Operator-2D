"""Fine-tune the saved Oracle hybrid checkpoint on the mixed domain library.

This is an adaptation, not a rebuild. The architecture (RGB pyramid, learned
forensic stem, ISN message passing, complex QSA, attention pooling, fusion
head) and every weight come from the checkpoint; only the learned decision
boundary moves. FF++ rows stay in the mix so face-manipulation behaviour is
replayed rather than forgotten.

Validation selects the checkpoint on macro per-bucket AUC, so one large bucket
cannot dominate. The threshold is chosen on the mixed validation set only, and
the test manifests are read once, after selection, by ``recalibrate.py``.

Example:

    python finetune/train_finetune.py \
      --checkpoint oracle-run-hybrid-pilot/best.pt \
      --train data/mixture/train.csv \
      --val data/mixture/val.csv \
      --output data/runs/oracle-finetune-v1 \
      --epochs 6 --batch-size 8
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

if __package__ in (None, ""):  # Allow `python finetune/train_finetune.py`.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

# sklearn (which loads pandas) must come before torch on some Windows builds,
# where the reverse order corrupts the heap at import time.
from finetune.metrics import summarise  # noqa: E402

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, WeightedRandomSampler  # noqa: E402

from oracle import build_model  # noqa: E402
from finetune.dataset import OracleMixtureDataset  # noqa: E402

DEFAULT_BUCKET_WEIGHTS = {
    "ffpp": 1.0,
    "synthetic_portrait": 1.0,
    "synthetic_art": 1.0,
    "real_photo": 1.0,
    "real_art": 1.0,
    "edited_photoshop": 1.0,
}


def parse_weights(value: str) -> dict[str, float]:
    weights = dict(DEFAULT_BUCKET_WEIGHTS)
    if not value:
        return weights
    for part in value.split(","):
        name, _, raw = part.partition("=")
        name = name.strip()
        if not name or not raw.strip():
            raise argparse.ArgumentTypeError(f"Expected bucket=weight pairs, got {part!r}")
        try:
            weights[name] = float(raw)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"Bad weight for {name!r}: {raw!r}") from exc
    if any(weight < 0 for weight in weights.values()):
        raise argparse.ArgumentTypeError("Bucket weights must be non-negative")
    return weights


def sampling_weights(info: list[dict], bucket_weights: dict[str, float], class_balance: bool) -> torch.Tensor:
    """Give each bucket a fixed share of the batch, split evenly across labels."""
    counts: dict[tuple[str, int], int] = {}
    bucket_counts: dict[str, int] = {}
    for row in info:
        counts[(row["bucket"], row["label"])] = counts.get((row["bucket"], row["label"]), 0) + 1
        bucket_counts[row["bucket"]] = bucket_counts.get(row["bucket"], 0) + 1
    weights = []
    for row in info:
        bucket_weight = bucket_weights.get(row["bucket"], 1.0)
        denominator = counts[(row["bucket"], row["label"])] if class_balance else bucket_counts[row["bucket"]]
        weights.append(bucket_weight * float(row["weight"]) / max(1, denominator))
    total = sum(weights)
    if total <= 0:
        raise ValueError("All sampling weights are zero; check --bucket-weights")
    return torch.tensor([weight / total for weight in weights], dtype=torch.double)


def evaluate_model(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """One pass in manifest order; the caller supplies bucket labels."""
    model.eval()
    labels, probabilities = [], []
    with torch.inference_mode():
        for features, target, _ in loader:
            features = features.to(device, non_blocking=True)
            logits = model(features)
            probabilities.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())
            labels.extend(target.tolist())
    return (np.asarray(labels, dtype=np.int64), np.asarray(probabilities, dtype=np.float64))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--train", required=True, type=Path, help="Mixed training manifest")
    parser.add_argument("--val", required=True, type=Path, help="Mixed validation manifest")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accum-steps", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4, help="Head learning rate")
    parser.add_argument("--backbone-lr", type=float, default=1e-5, help="Pretrained RGB learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=1,
                        help="Train only the forensic/ISN/QSA path first (0 disables)")
    parser.add_argument("--bucket-weights", type=parse_weights, default=DEFAULT_BUCKET_WEIGHTS,
                        help="Comma-separated bucket=weight, e.g. ffpp=1.2,synthetic_art=1.0")
    parser.add_argument("--class-balance", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jitter", action="store_true",
                        help="Random 85-100%% crop during training (reviewed art loses edges)")
    parser.add_argument("--image-size", type=int, default=None,
                        help="Override the checkpoint input size (defaults to the checkpoint value)")
    parser.add_argument("--select-metric", choices=("macro_bucket_auc", "overall_auc"),
                        default="macro_bucket_auc")
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit-train", type=int, default=None,
                        help="Debug: use only the first N training pairs")
    parser.add_argument("--resume", action="store_true",
                        help="Continue from <output>/last.pt if it exists, else start fresh")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.accum_steps) < 1:
        parser.error("epochs, batch-size and accum-steps must be positive")
    if args.lr <= 0 or args.backbone_lr <= 0:
        parser.error("learning rates must be positive")
    if not 0.0 <= args.label_smoothing < 1.0:
        parser.error("--label-smoothing must be in [0, 1)")
    if args.freeze_backbone_epochs < 0:
        parser.error("--freeze-backbone-epochs must be non-negative")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = dict(checkpoint["config"])
    if config.get("architecture") != "hybrid" or config.get("input_mode") != "hybrid":
        parser.error("This fine-tune adapts the hybrid RGB + forensic checkpoint; "
                     f"got architecture={config.get('architecture')!r}, input_mode={config.get('input_mode')!r}")
    image_size = args.image_size or int(config.get("image_size", 224))
    model = build_model(config, load_pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    print(f"Loaded {args.checkpoint} (epoch {checkpoint.get('epoch')}, "
          f"width={config.get('width')}, grid={config.get('grid_size')}, "
          f"attention={config.get('attention')})", flush=True)

    train_dataset = OracleMixtureDataset(args.train, image_size=image_size,
                                         input_mode="hybrid", training=True,
                                         jitter=args.jitter)
    val_dataset = OracleMixtureDataset(args.val, image_size=image_size, input_mode="hybrid")
    if args.limit_train:
        train_dataset.samples = train_dataset.samples[:args.limit_train]
        train_dataset.rows = train_dataset.rows[:args.limit_train]
    train_info = train_dataset.row_info()
    val_buckets = [row["bucket"] for row in val_dataset.row_info()]
    if not train_info:
        parser.error("Training manifest is empty")
    train_labels = {row["label"] for row in train_info}
    if len(train_labels) != 2:
        parser.error(f"Training manifest needs both classes; found {sorted(train_labels)}")
    weights = sampling_weights(train_info, args.bucket_weights, args.class_balance)
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    loader_args = {"batch_size": args.batch_size, "num_workers": args.workers,
                   "pin_memory": device.type == "cuda", "persistent_workers": args.workers > 0}
    train_loader = DataLoader(train_dataset, sampler=sampler, **loader_args)
    val_loader = DataLoader(val_dataset, shuffle=False, **{k: v for k, v in loader_args.items()
                                                          if k != "persistent_workers"})

    args.output.mkdir(parents=True, exist_ok=True)
    backbone_modules = (model.rgb_stem, model.rgb_layer1, model.rgb_layer2,
                        model.rgb_layer3, model.rgb_layer4)
    backbone_params = [p for module in backbone_modules for p in module.parameters()]
    optimizer = torch.optim.AdamW(model.parameter_groups(args.lr, args.backbone_lr),
                                  lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs,
                                                           eta_min=args.lr * 0.05)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    run_config = {key: (str(value) if isinstance(value, Path) else value)
                  for key, value in vars(args).items()}
    run_config.update({"device": str(device), "image_size": image_size,
                       "checkpoint_source": str(args.checkpoint),
                       "base_checkpoint_epoch": checkpoint.get("epoch"),
                       "base_validation_threshold": checkpoint.get("validation_threshold"),
                       "base_architecture": config.get("architecture"),
                       "train_rows": len(train_dataset), "val_rows": len(val_dataset),
                       "train_buckets": sorted({row["bucket"] for row in train_info}),
                       "class_balanced_sampler": args.class_balance})
    run_config.pop("token", None)
    (args.output / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    history_path = args.output / "history.csv"
    history_fields = ["epoch", "train_loss", "train_accuracy", "val_auc", "macro_bucket_auc",
                      "val_balanced_accuracy", "lr_head", "lr_backbone", "backbone_frozen", "seconds"]
    best_score, stale, best_epoch = -math.inf, 0, 0
    start_epoch = 1
    resume_path = args.output / "last.pt"
    if args.resume and resume_path.is_file():
        state = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"]) + 1
        best_score = float(state["best_score"])
        stale = int(state["stale"])
        best_epoch = int(state["best_epoch"])
        print(f"Resumed {resume_path} after epoch {start_epoch - 1} "
              f"(best so far {best_score:.4f} at epoch {best_epoch})", flush=True)
    if start_epoch > args.epochs:
        print(f"Nothing to do: last.pt already reached epoch {args.epochs}. "
              f"Pass a larger --epochs or delete {resume_path}.")
        return

    # Append when resuming so a disconnect does not erase the earlier epochs.
    append = start_epoch > 1 and history_path.is_file()
    with history_path.open("a" if append else "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=history_fields)
        if not append:
            writer.writeheader()
        for epoch in range(start_epoch, args.epochs + 1):
            frozen = epoch <= args.freeze_backbone_epochs
            for parameter in backbone_params:
                parameter.requires_grad = not frozen
            model.train()
            started, loss_sum, seen, correct = time.time(), 0.0, 0, 0
            optimizer.zero_grad(set_to_none=True)
            for step, (features, target, _) in enumerate(train_loader, start=1):
                features = features.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                logits = model(features)
                loss = criterion(logits, target) / args.accum_steps
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at epoch {epoch}, step {step}")
                # The checkpoint was trained in fp32 and the local frame uses
                # torch.linalg.eigh, which has no half-precision CUDA kernel.
                loss.backward()
                if step % args.accum_steps == 0:
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                correct += int((logits.detach().argmax(dim=1) == target).sum().item())
                loss_sum += loss.item() * args.accum_steps * len(target)
                seen += len(target)
                if step % 50 == 0:
                    print(f"  epoch {epoch} step {step}/{len(train_loader)} "
                          f"loss={loss_sum / max(seen, 1):.4f}", flush=True)
            if seen == 0:
                raise RuntimeError("The training loader produced no batches")
            scheduler.step()

            labels, probabilities = evaluate_model(model, val_loader, device)
            # 0.5 is only used for reporting during training; the deployed cutoff
            # is chosen on the full validation mixture by recalibrate.py.
            validation = summarise(val_buckets, labels, probabilities, 0.5)
            score = (validation["macro_bucket_auc"] if args.select_metric == "macro_bucket_auc"
                     else validation["overall"]["roc_auc"])
            score = -1.0 if score is None else float(score)
            row = {"epoch": epoch, "train_loss": loss_sum / max(seen, 1),
                   "train_accuracy": correct / max(seen, 1),
                   "val_auc": validation["overall"]["roc_auc"],
                   "macro_bucket_auc": validation["macro_bucket_auc"],
                   "val_balanced_accuracy": validation["overall"]["balanced_accuracy"],
                   "lr_head": optimizer.param_groups[0]["lr"],
                   "lr_backbone": optimizer.param_groups[1]["lr"],
                   "backbone_frozen": int(frozen), "seconds": round(time.time() - started, 1)}
            writer.writerow(row)
            handle.flush()
            bucket_text = " ".join(f"{name}={entry['auc']:.3f}" if entry.get("auc") is not None
                                   else f"{name}=n/a"
                                   for name, entry in sorted(validation["bucket_discrimination"].items()))
            print(f"epoch {epoch:03d}/{args.epochs} loss={row['train_loss']:.4f} "
                  f"train_acc={row['train_accuracy']:.4f} val_auc={row['val_auc']:.4f} "
                  f"macro_auc={row['macro_bucket_auc']} frozen={int(frozen)} "
                  f"({row['seconds']:.0f}s)\n  buckets: {bucket_text}", flush=True)
            improved = score > best_score
            if improved:
                best_score, stale, best_epoch = score, 0, epoch
                torch.save({"model": model.state_dict(),
                            "config": {**config, "image_size": image_size,
                                       "finetuned": True,
                                       "finetune_run": str(args.output),
                                       "dataset": f"mixture:{args.train.parent.name}"},
                            "validation_threshold": float(checkpoint.get("validation_threshold", 0.5)),
                            "epoch": epoch,
                            "selection_metric": args.select_metric,
                            "selection_score": score,
                            "val_metrics_uncalibrated": validation,
                            "finetune": {"base_checkpoint_epoch": checkpoint.get("epoch"),
                                         "train_manifest": str(args.train),
                                         "val_manifest": str(args.val),
                                         "bucket_weights": args.bucket_weights}},
                           args.output / "best.pt")
                (args.output / "validation_metrics.json").write_text(
                    json.dumps(validation, indent=2, sort_keys=True), encoding="utf-8")
                print(f"  saved best.pt (epoch {epoch}, {args.select_metric}={score:.4f})", flush=True)
            else:
                stale += 1
            # Written every epoch so a dropped session resumes here instead of
            # starting the schedule over.
            torch.save({"model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "epoch": epoch, "best_score": best_score, "stale": stale,
                        "best_epoch": best_epoch},
                       resume_path)
            if not improved and stale >= args.patience:
                print(f"Early stop: no improvement for {stale} epochs", flush=True)
                break
    print(f"\nBest checkpoint: {args.output / 'best.pt'} (epoch {best_epoch}, "
          f"{args.select_metric}={best_score:.4f})")
    print("Next: python finetune/recalibrate.py --checkpoint <run>/best.pt "
          "--val <mixture>/val.csv --test <mixture>/test.csv")


if __name__ == "__main__":
    main()
