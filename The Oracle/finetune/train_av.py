"""Fine-tune The Oracle's video, audio and fusion branches on a clip manifest.

Only the audiovisual branches train. The image checkpoint passed via
``--checkpoint`` is loaded frozen, so the shipped image behaviour is preserved
and a run costs a fraction of a full retrain.

Three losses are optimised together, each masked to the clips where that label
exists:

* ``fused``  — is the clip manipulated, in either stream
* ``video``  — is the visual stream manipulated
* ``audio``  — is the audio stream manipulated

Keeping the per-modality losses is what makes the model able to answer the three
questions separately instead of collapsing to one verdict.

Usage:
    python finetune/train_av.py \
        --checkpoint data/runs/oracle-finetune-v1/best.pt \
        --train data/av/train.csv --val data/av/val.csv \
        --output data/runs/oracle-av-v1 --epochs 6 --batch-size 4
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finetune.av_dataset import ClipDataset, collate, read_manifest  # noqa: E402
from oracle.av import OracleAVDetector  # noqa: E402

AUDIO_SECONDS = 4.0
SAMPLE_RATE = 16000


def masked_loss(logits: torch.Tensor, labels: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Cross entropy over the rows that carry a label, zero when none do."""
    if not valid.any():
        return logits.sum() * 0.0
    return torch.nn.functional.cross_entropy(logits[valid], labels[valid])


@torch.no_grad()
def evaluate(model: OracleAVDetector, loader: DataLoader, device: torch.device) -> dict:
    """Per-modality and fused AUC/accuracy on a loader."""
    model.eval()
    collected: dict[str, list] = {key: [] for key in ("fused", "video", "audio")}
    labels: dict[str, list] = {key: [] for key in ("fused", "video", "audio")}

    for batch in loader:
        batch = _to_device(batch, device)
        outputs = model(batch["rgb"], batch["forensic"], batch["audio"],
                        video_mask=batch["has_video"], audio_mask=batch["has_audio"])
        for key, label_key, mask_key in (("fused", "fused_label", None),
                                         ("video", "video_label", "has_video"),
                                         ("audio", "audio_label", "has_audio")):
            valid = batch[label_key] >= 0
            if mask_key:
                valid = valid & batch[mask_key]
            if not valid.any():
                continue
            probability = torch.softmax(outputs[key][valid], dim=-1)[:, 1]
            collected[key].extend(probability.cpu().tolist())
            labels[key].extend(batch[label_key][valid].cpu().tolist())

    report: dict[str, dict] = {}
    for key in ("fused", "video", "audio"):
        if not collected[key]:
            continue
        values, truth = collected[key], labels[key]
        accuracy = sum((p >= 0.5) == bool(t) for p, t in zip(values, truth)) / len(truth)
        auc = (roc_auc_score(truth, values)
               if len(set(truth)) > 1 else float("nan"))
        report[key] = {"auc": float(auc), "accuracy": float(accuracy), "n": len(truth)}
    return report


def _to_device(batch: dict, device: torch.device) -> dict:
    for key, value in list(batch.items()):
        if torch.is_tensor(value):
            batch[key] = value.to(device)
    return batch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="Frozen image best.pt")
    parser.add_argument("--train", required=True, help="Training clip manifest CSV")
    parser.add_argument("--val", required=True, help="Validation clip manifest CSV")
    parser.add_argument("--output", required=True, help="Run directory")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--frames", type=int, default=8, help="Frames sampled per clip")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=3e-4, help="Fusion head learning rate")
    parser.add_argument("--branch-lr", type=float, default=1e-4,
                        help="Learning rate for the video and audio stencil branches")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else torch.device(args.device)
    run_dir = Path(args.output)
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"device: {device}  output: {run_dir}", flush=True)

    def build_loader(manifest: str, shuffle: bool) -> DataLoader:
        dataset = ClipDataset(read_manifest(manifest), frames=args.frames,
                              image_size=args.image_size,
                              audio_seconds=AUDIO_SECONDS, sample_rate=SAMPLE_RATE)
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle,
                          num_workers=args.workers, collate_fn=collate,
                          pin_memory=(device.type == "cuda"))

    train_loader = build_loader(args.train, True)
    val_loader = build_loader(args.val, False)
    print(f"train clips {len(train_loader.dataset)}  val clips {len(val_loader.dataset)}",
          flush=True)

    model = OracleAVDetector(args.checkpoint, frames=args.frames,
                             video_grid=8, audio_time_bins=24).to(device)
    print(f"trainable parameters: {model.trainable_parameter_count():,}", flush=True)

    groups = model.trainable_parameter_groups(
        lr=args.lr, video_lr=args.branch_lr, audio_lr=args.branch_lr, fusion_lr=args.lr)
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    start_epoch, best_auc = 0, float("-inf")
    resume_path = run_dir / "last.pt"
    if args.resume and resume_path.is_file():
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"]) + 1
        best_auc = float(state.get("best_auc", float("-inf")))
        print(f"resumed at epoch {start_epoch} (best fused AUC {best_auc:.4f})", flush=True)

    history_path = run_dir / "av_history.csv"
    if not history_path.exists():
        with history_path.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(
                ["epoch", "train_loss", "fused_auc", "video_auc", "audio_auc", "seconds"])

    stale = 0
    for epoch in range(start_epoch, args.epochs):
        model.train()
        started = time.time()
        running, seen = 0.0, 0

        for step, batch in enumerate(train_loader):
            batch = _to_device(batch, device)
            outputs = model(batch["rgb"], batch["forensic"], batch["audio"],
                            video_mask=batch["has_video"], audio_mask=batch["has_audio"])

            video_valid = (batch["video_label"] >= 0) & batch["has_video"]
            audio_valid = (batch["audio_label"] >= 0) & batch["has_audio"]
            fused_valid = batch["fused_label"] >= 0

            loss = (masked_loss(outputs["fused"], batch["fused_label"], fused_valid)
                    + masked_loss(outputs["video"], batch["video_label"], video_valid)
                    + masked_loss(outputs["audio"], batch["audio_label"], audio_valid))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()

            running += float(loss)
            seen += 1
            if step % 20 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss {loss.item():.4f}",
                      flush=True)

        scheduler.step()
        metrics = evaluate(model, val_loader, device)
        average = running / max(seen, 1)
        fused_auc = metrics.get("fused", {}).get("auc", float("nan"))
        print(f"epoch {epoch:02d} loss {average:.4f} "
              f"fused AUC {fused_auc:.4f} "
              f"video {metrics.get('video', {}).get('auc', float('nan')):.4f} "
              f"audio {metrics.get('audio', {}).get('auc', float('nan')):.4f} "
              f"({time.time() - started:.0f}s)", flush=True)

        with history_path.open("a", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow([
                epoch, f"{average:.6f}",
                f"{fused_auc:.6f}",
                f"{metrics.get('video', {}).get('auc', float('nan')):.6f}",
                f"{metrics.get('audio', {}).get('auc', float('nan')):.6f}",
                f"{time.time() - started:.1f}",
            ])

        # A NaN AUC means one class was missing in validation; never treat that
        # as an improvement.
        improved = fused_auc == fused_auc and fused_auc > best_auc
        if improved:
            best_auc, stale = fused_auc, 0
            torch.save({
                "av_model": model.state_dict(),
                "image_checkpoint": str(Path(args.checkpoint).resolve()),
                "config": {
                    "frames": args.frames, "image_size": args.image_size,
                    "video_grid": 8, "audio_time_bins": 24,
                    "audio_seconds": AUDIO_SECONDS, "sample_rate": SAMPLE_RATE,
                },
                "metrics": metrics,
                "epoch": epoch,
            }, run_dir / "best.av.pt")
            print(f"  saved best.av.pt (fused AUC {best_auc:.4f})", flush=True)
        else:
            stale += 1
            if stale >= args.patience:
                print(f"early stop: no improvement for {stale} epochs", flush=True)
                break

        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "epoch": epoch,
                    "best_auc": best_auc}, resume_path)

    (run_dir / "av_run_config.json").write_text(json.dumps({
        "args": vars(args), "best_fused_auc": best_auc,
    }, indent=2), encoding="utf-8")
    print(f"done. best fused AUC {best_auc:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
