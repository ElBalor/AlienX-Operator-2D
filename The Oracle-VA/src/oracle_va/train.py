"""Train Oracle-VA from random initialization on paired labeled AV clips."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import PairedAVDataset, read_manifest
from .engine import HEADS, choose_threshold, collect_scores, seed_everything, summarize
from .model import OracleVAModel


def _save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def _class_weights(rows: list[dict], device: torch.device) -> dict[str, torch.Tensor]:
    training = [row for row in rows if row["split"] == "train"]
    weights = {}
    for head in HEADS:
        labels = np.asarray([row[f"{head}_label"] for row in training], dtype=np.int64)
        positives = int((labels == 1).sum())
        negatives = int((labels == 0).sum())
        if positives == 0 or negatives == 0:
            raise ValueError(f"Training split must contain both classes for {head}")
        # Cap extreme weights so an accidental mild imbalance cannot destabilize training.
        weights[head] = torch.tensor([min(20.0, negatives / positives)], device=device)
    return weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--clip-seconds", type=float, default=3.0)
    parser.add_argument("--sample-rate", type=int, default=16_000)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--temporal-layers", type=int, default=2)
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.frames, args.image_size,
           args.gradient_accumulation) < 1 or args.workers < 0:
        parser.error("epochs, batch-size, frames, image-size, gradient-accumulation must be positive")
    if args.patience < 0 or args.learning_rate <= 0 or args.clip_seconds <= 0:
        parser.error("patience must be nonnegative; learning-rate and clip-seconds must be positive")

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    seed_everything(args.seed, use_cuda=device.type == "cuda")
    amp = not args.no_amp and device.type == "cuda"
    rows = read_manifest(args.manifest)
    print(f"Device: {device}; AMP: {amp}; rows: "
          f"train={sum(r['split'] == 'train' for r in rows)} "
          f"validation={sum(r['split'] == 'validation' for r in rows)} "
          f"test={sum(r['split'] == 'test' for r in rows)}", flush=True)
    dataset_kwargs = dict(frames=args.frames, image_size=args.image_size,
                          clip_seconds=args.clip_seconds, sample_rate=args.sample_rate,
                          seed=args.seed)
    train_ds = PairedAVDataset(rows, "train", **dataset_kwargs)
    val_ds = PairedAVDataset(rows, "validation", **dataset_kwargs)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        pin_memory=device.type == "cuda", persistent_workers=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        pin_memory=device.type == "cuda", persistent_workers=False,
    )

    model_config = {
        "width": args.width,
        "temporal_layers": args.temporal_layers,
        "attention_heads": args.attention_heads,
        "dropout": args.dropout,
        "sample_rate": args.sample_rate,
    }
    data_config = {
        "frames": args.frames, "image_size": args.image_size,
        "clip_seconds": args.clip_seconds, "sample_rate": args.sample_rate,
        "manifest": str(args.manifest.resolve()),
    }
    model = OracleVAModel(**model_config).to(device)  # Random initialization: no pretrained weights.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    positive_weights = _class_weights(rows, device)
    losses = {head: nn.BCEWithLogitsLoss(pos_weight=positive_weights[head]) for head in HEADS}
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    history_path = args.output_dir / "history.jsonl"
    best_auc = -float("inf")
    best_epoch = 0
    stale_epochs = 0

    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        train_ds.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_total = 0.0
        seen = 0
        batches = len(train_loader)
        for step, batch in enumerate(train_loader, start=1):
            interval = max(1, batches // 20)
            if step == 1 or step == batches or step % interval == 0:
                print(f"epoch {epoch:03d} batch {step:04d}/{batches:04d}", flush=True)
            video = batch["video"].to(device, non_blocking=True)
            audio = batch["audio"].to(device, non_blocking=True)
            targets = {head: batch[f"{head}_label"].to(device, non_blocking=True)
                       for head in HEADS}
            with torch.autocast(device_type="cuda", dtype=torch.float16,
                                enabled=amp):
                logits = model(video=video, audio=audio)
                parts = [losses[head](logits[f"{head}_logit"].float(), targets[head])
                         for head in HEADS]
                loss = torch.stack(parts).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch={epoch}, step={step}")
            scaler.scale(loss / args.gradient_accumulation).backward()
            should_step = (step % args.gradient_accumulation == 0 or step == batches)
            if should_step:
                scaler.unscale_(optimizer)
                remainder = step % args.gradient_accumulation
                if remainder:
                    correction = args.gradient_accumulation / remainder
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.mul_(correction)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            batch_size = int(video.shape[0])
            loss_total += float(loss.detach()) * batch_size
            seen += batch_size

        val_scores = collect_scores(model, val_loader, device, amp=amp)
        thresholds = {head: choose_threshold(*val_scores[head]) for head in HEADS}
        val_metrics = {head: summarize(*val_scores[head], thresholds[head]) for head in HEADS}
        scheduler.step()
        epoch_record = {
            "epoch": epoch, "loss": loss_total / max(seen, 1),
            "learning_rate": optimizer.param_groups[0]["lr"],
            "validation": val_metrics,
            "seconds": time.perf_counter() - started,
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(epoch_record) + "\n")
        print(
            f"epoch {epoch:03d}/{args.epochs} loss={epoch_record['loss']:.4f} "
            f"val_video_auc={val_metrics['video']['roc_auc']:.4f} "
            f"val_audio_auc={val_metrics['audio']['roc_auc']:.4f} "
            f"val_joint_auc={val_metrics['joint']['roc_auc']:.4f} "
            f"val_joint_bacc={val_metrics['joint']['balanced_accuracy']:.4f} "
            f"({epoch_record['seconds']:.1f}s)", flush=True,
        )

        checkpoint = {
            "schema_version": 1,
            "model_type": "oracle_va_from_scratch",
            "model_config": model_config,
            "data_config": data_config,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch,
            "seed": args.seed,
            "validation_thresholds": thresholds,
            "validation_metrics": val_metrics,
        }
        _save_checkpoint(args.output_dir / "last.pt", checkpoint)
        if val_metrics["joint"]["roc_auc"] > best_auc:
            best_auc = val_metrics["joint"]["roc_auc"]
            best_epoch = epoch
            stale_epochs = 0
            _save_checkpoint(args.output_dir / "best.pt", checkpoint)
        else:
            stale_epochs += 1
        if args.patience and stale_epochs >= args.patience:
            print(f"Early stopping after {epoch} epochs; best epoch={best_epoch} "
                  f"val_joint_auc={best_auc:.4f}", flush=True)
            break

    print(f"Best checkpoint: {(args.output_dir / 'best.pt').resolve()} (epoch {best_epoch}, "
          f"val_joint_auc={best_auc:.4f})")


if __name__ == "__main__":
    main()
