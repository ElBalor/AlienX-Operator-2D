"""Train The Oracle: one multimodal stencil model over image, video and audio.

    python train.py --train manifests/train.csv --val manifests/val.csv --output runs/oracle

A manifest row is a clip: ``path`` (video or image file), ``video_label`` and/or
``audio_label`` (0 real, 1 fake, blank if that modality is absent), optional
``group``, optional ``audio_path`` for synthetic pairing, ``pairing``.

Four heads are optimised in one step and reported separately every epoch:

    image   per-frame real/fake, from the still-image stencil branch
    video   motion realism, from the space-time stencil
    audio   speech realism, from the spectrogram stencil
    fused   the pair jointly

The fused number is never allowed to hide the other three, because a corpus
where audio is trivially separable and video is not would otherwise report a
great "multimodal" score that is really one stream.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Import order matters on Windows: PIL must load before sklearn, and sklearn
# before torch, otherwise the libexpat DLLs conflict and torch loses its
# CUDA driver handle.
try:
    import PIL.Image  # noqa: F401
except Exception:
    pass
import sklearn  # noqa: F401

import torch
import numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader

from sklearn.metrics import roc_auc_score

from oracle import (OracleMultimodal, manipulation_types_for)  # noqa: E402
from oracle.dataset import ClipDataset, collate, read_manifest  # noqa: E402

try:
    from qsa import spectral_clamp as _spectral_clamp
except Exception:  # pragma: no cover - qsa is a declared dependency
    _spectral_clamp = None

HEADS = ("image", "video", "audio", "fused")


def _auc(logits: torch.Tensor, labels: torch.Tensor) -> float | None:
    """AUC over the rows with a known label, or None if one class is missing.

    Binary labels use the fake-class probability; multi-class labels use the
    macro-averaged one-vs-rest AUC so a single dominant class cannot hide the
    rest.
    """
    keep = labels >= 0
    if keep.sum() < 2:
        return None
    targets = labels[keep].cpu().numpy()
    if len(set(targets.tolist())) < 2:
        return None
    scores = logits[keep].detach().float().cpu().numpy()
    num_classes = scores.shape[1]
    present = sorted(set(int(x) for x in targets.tolist()))
    if len(present) < 2:
        return None
    if len(present) == 2:
        pos = present[-1]
        return float(roc_auc_score(targets, scores[:, pos]))
    try:
        sub = scores[:, present]
        sub = sub - sub.max(axis=1, keepdims=True)
        prob = np.exp(sub)
        prob = prob / prob.sum(axis=1, keepdims=True)
        return float(roc_auc_score(targets, prob, multi_class="ovr",
                                  average="macro", labels=present))
    except ValueError:
        return None


def _masked_bce(logits: torch.Tensor, labels: torch.Tensor,
                smoothing: float = 0.0) -> torch.Tensor:
    """Cross-entropy over the rows that actually carry a label for this head."""
    keep = labels >= 0
    if not bool(keep.any()):
        return logits.sum() * 0.0
    return F.cross_entropy(logits[keep], labels[keep], label_smoothing=smoothing)


def run_epoch(model: OracleMultimodal, loader: DataLoader, device: torch.device,
              *, optimizer: torch.optim.Optimizer | None = None,
              smoothing: float = 0.0, weights: dict | None = None,
              grad_clip: float = 1.0) -> dict:
    """One pass over the loader. Trains when ``optimizer`` is given."""
    training = optimizer is not None
    model.train(training)
    weights = weights or {"image": 0.5, "video": 0.5, "audio": 0.5, "fused": 1.0}

    totals = {name: 0.0 for name in HEADS}
    collected = {name: [] for name in HEADS}
    labels_seen = {"image": [], "video": [], "audio": [], "fused": []}
    count = 0

    for batch in loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        forensic = batch["forensic"].to(device, non_blocking=True)
        audio = batch["audio"].to(device, non_blocking=True)
        video_label = batch["video_label"].to(device)
        audio_label = batch["audio_label"].to(device)
        fused_label = batch["fused_label"].to(device)
        video_mask = batch["has_video"].to(device)
        audio_mask = batch["has_audio"].to(device)

        with torch.set_grad_enabled(training):
            out = model(rgb, forensic, audio,
                        video_mask=video_mask, audio_mask=audio_mask)

        # The image head is trained by every frame label in the batch, so a clip
        # with 8 frames contributes 8 image examples, not one.
        frame_logits = out["image_frames"]
        frame_labels = video_label[:, None].expand(-1, frame_logits.shape[1])
        num_classes = frame_logits.shape[-1]
        losses = {
            "image": _masked_bce(frame_logits.reshape(-1, num_classes),
                                 frame_labels.reshape(-1), smoothing),
            "video": _masked_bce(out["video"], video_label, smoothing),
            "audio": _masked_bce(out["audio"], audio_label, smoothing),
            "fused": _masked_bce(out["fused"], fused_label, smoothing),
        }
        loss = sum(weights[name] * losses[name] for name in HEADS)

        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            if _spectral_clamp is not None:
                _spectral_clamp(model, gamma=1.0)

        count += 1
        for name in HEADS:
            totals[name] += float(losses[name].detach())
        collected["image"].append(out["image"].detach())
        collected["video"].append(out["video"].detach())
        collected["audio"].append(out["audio"].detach())
        collected["fused"].append(out["fused"].detach())
        labels_seen["image"].append(video_label)
        labels_seen["video"].append(video_label)
        labels_seen["audio"].append(audio_label)
        labels_seen["fused"].append(fused_label)

    report = {"loss": float(loss.detach()) if count else 0.0}
    for name in HEADS:
        report[f"loss_{name}"] = totals[name] / max(count, 1)
        logits = torch.cat(collected[name], dim=0)
        labels = torch.cat(labels_seen[name], dim=0)
        auc = _auc(logits, labels)
        report[f"auc_{name}"] = auc
    scored = [report[f"auc_{name}"] for name in HEADS if report[f"auc_{name}"] is not None]
    report["auc_mean"] = sum(scored) / len(scored) if scored else None
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", required=True, help="training manifest csv")
    parser.add_argument("--val", required=True, help="validation manifest csv")
    parser.add_argument("--output", required=True, help="run directory")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--image-lr", type=float, default=None)
    parser.add_argument("--video-lr", type=float, default=None)
    parser.add_argument("--audio-lr", type=float, default=None)
    parser.add_argument("--fusion-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--audio-seconds", type=float, default=4.0)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--image-width", type=int, default=128)
    parser.add_argument("--image-blocks", type=int, default=3)
    parser.add_argument("--image-grid", type=int, default=24)
    parser.add_argument("--video-width", type=int, default=128)
    parser.add_argument("--video-blocks", type=int, default=2)
    parser.add_argument("--video-grid", type=int, default=8)
    parser.add_argument("--audio-width", type=int, default=128)
    parser.add_argument("--audio-blocks", type=int, default=3)
    parser.add_argument("--audio-freq-bins", type=int, default=16)
    parser.add_argument("--audio-time-bins", type=int, default=32)
    parser.add_argument("--fusion-width", type=int, default=256)
    parser.add_argument("--delta-dim", type=int, default=64,
                        help="thermal delta-rule state width; 0 disables the scan")
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--image-loss-weight", type=float, default=0.5)
    parser.add_argument("--video-loss-weight", type=float, default=0.5)
    parser.add_argument("--audio-loss-weight", type=float, default=0.5)
    parser.add_argument("--fused-loss-weight", type=float, default=1.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preset", default="ffpp",
                        choices=["ffpp", "universal"],
                        help="manipulation-class set: ffpp (5) or universal (7)")
    parser.add_argument("--num-classes", type=int, default=None,
                        help="override the number of manipulation classes")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true",
                        help="continue from <output>/last.pt")
    parser.add_argument("--init-from", default=None,
                        help="warm start: copy tensors whose shapes match")
    parser.add_argument("--no-ssm", action="store_true")
    parser.add_argument("--no-autoregressive", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if args.num_classes is None:
        args.num_classes = (7 if args.preset == "universal" else 5)
    args.manipulation_types = list(manipulation_types_for(
        preset=args.preset, num_classes=args.num_classes))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    train_records = read_manifest(args.train)
    val_records = read_manifest(args.val)
    if args.limit_train:
        train_records = train_records[:args.limit_train]

    def make_loader(records, shuffle):
        dataset = ClipDataset(records, frames=args.frames, image_size=args.image_size,
                              audio_seconds=args.audio_seconds,
                              sample_rate=args.sample_rate)
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle,
                          num_workers=args.workers, collate_fn=collate,
                          pin_memory=(device.type == "cuda"),
                          drop_last=shuffle)

    train_loader = make_loader(train_records, True)
    val_loader = make_loader(val_records, False)

    model = OracleMultimodal(
        image_width=args.image_width, image_blocks=args.image_blocks,
        image_grid=args.image_grid, video_width=args.video_width,
        video_blocks=args.video_blocks, video_grid=args.video_grid,
        audio_width=args.audio_width, audio_blocks=args.audio_blocks,
        audio_freq_bins=args.audio_freq_bins, audio_time_bins=args.audio_time_bins,
        fusion_width=args.fusion_width, heads=args.heads, dropout=args.dropout,
        frames=args.frames, delta_dim=args.delta_dim, use_ssm=not args.no_ssm,
        use_autoregressive=not args.no_autoregressive,
        num_classes=args.num_classes,
        manipulation_types=tuple(args.manipulation_types),
    ).to(device)

    if args.init_from:
        state = torch.load(args.init_from, map_location="cpu", weights_only=False)
        state = state.get("model") or state.get("state_dict") or state
        own = model.state_dict()
        carried = {k: v for k, v in state.items()
                   if k in own and own[k].shape == v.shape}
        model.load_state_dict({**own, **carried})
        print(f"warm start: carried {len(carried)}/{len(own)} tensors from "
              f"{args.init_from}", flush=True)

    optimizer = torch.optim.AdamW(
        model.parameter_groups(args.lr, image_lr=args.image_lr,
                                   video_lr=args.video_lr, audio_lr=args.audio_lr,
                                   fusion_lr=args.fusion_lr),
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)


    weights = {"image": args.image_loss_weight, "video": args.video_loss_weight,
               "audio": args.audio_loss_weight, "fused": args.fused_loss_weight}

    history_path = output / "history.csv"
    best_auc, start_epoch = -1.0, 0
    if args.resume and (output / "last.pt").is_file():
        payload = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        best_auc = payload.get("best_auc", -1.0)
        start_epoch = payload.get("epoch", 0)
        print(f"resumed at epoch {start_epoch} (best auc {best_auc:.4f})", flush=True)

    (output / "run_config.json").write_text(json.dumps(
        {"args": vars(args), "model_config": model.model_config(),
         "train_rows": len(train_records), "val_rows": len(val_records)},
        indent=2), encoding="utf-8")

    print(f"trainable parameters: {model.trainable_parameter_count():,}", flush=True)
    header = ["epoch", "train_loss", "train_auc_mean",
              "val_loss", "val_auc_image", "val_auc_video", "val_auc_audio",
              "val_auc_fused", "val_auc_mean", "lr", "seconds"]
    with history_path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerow(header)

    for epoch in range(start_epoch, args.epochs):
        started = time.time()
        train_report = run_epoch(model, train_loader, device, optimizer=optimizer,
                                 smoothing=args.label_smoothing, weights=weights,
                                 grad_clip=args.grad_clip)
        with torch.no_grad():
            val_report = run_epoch(model, val_loader, device, smoothing=0.0,
                                   weights=weights, grad_clip=args.grad_clip)
        scheduler.step()
        elapsed = time.time() - started

        def fmt(value):
            return "  n/a" if value is None else f"{value:.4f}"

        print(f"epoch {epoch + 1:>2}  loss {train_report['loss']:.4f}  "
              f"| val img {fmt(val_report['auc_image'])} "
              f"vid {fmt(val_report['auc_video'])} "
              f"aud {fmt(val_report['auc_audio'])} "
              f"fused {fmt(val_report['auc_fused'])} "
              f"| mean {fmt(val_report['auc_mean'])}  {elapsed:.0f}s", flush=True)

        with history_path.open("a", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow([
                epoch + 1, f"{train_report['loss']:.6f}", fmt(train_report["auc_mean"]),
                f"{val_report['loss']:.6f}", fmt(val_report["auc_image"]),
                fmt(val_report["auc_video"]), fmt(val_report["auc_audio"]),
                fmt(val_report["auc_fused"]), fmt(val_report["auc_mean"]),
                f"{scheduler.get_last_lr()[0]:.6g}", f"{elapsed:.1f}",
            ])

        payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                   "scheduler": scheduler.state_dict(), "epoch": epoch + 1,
                   "best_auc": best_auc, "model_config": model.model_config(),
                   "manipulation_types": args.manipulation_types,
                   "preset": args.preset, "args": vars(args)}
        torch.save(payload, output / "last.pt")
        score = val_report["auc_mean"]
        if score is not None and score > best_auc:
            best_auc = score
            payload["best_auc"] = best_auc
            torch.save(payload, output / "best.pt")

    print(f"done. best mean AUC {best_auc:.4f}; weights in {output / 'best.pt'}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
