"""Train the optional six-domain head on frozen Oracle hybrid features.

The released checkpoint answers real vs fake. This script adds a second head
that answers "which trained domain does this resemble most": FF++ deepfakes,
AI-generated portraits, AI-generated artwork, Photoshop-style edits, real
photographs, or real artwork. It does not touch the binary head or any
backbone weight, so the existing thresholds and decisions stay valid.

Embeddings are extracted once per split, then the small MLP is fitted on those
vectors, so a full run is minutes rather than hours on a Colab GPU.

Example:

    python finetune/train_domain_head.py \
      --checkpoint data/runs/oracle-finetune-v1/calibration/best.calibrated.pt \
      --train data/mixture/train.csv --val data/mixture/val.csv \
      --test data/mixture/test.csv \
      --output data/runs/oracle-finetune-v1/calibration/best.domains.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # Allow `python finetune/train_domain_head.py`.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from oracle import build_model
from oracle.domain_head import DOMAIN_KEYS, DOMAIN_KINDS, DOMAIN_LABELS, OracleDomainHead
from finetune.dataset import OracleMixtureDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True, help="Train manifest written by build_mixture.py")
    parser.add_argument("--val", type=Path, required=True, help="Validation manifest used for early stopping")
    parser.add_argument("--test", type=Path, default=None, help="Optional held-out manifest, read once at the end")
    parser.add_argument("--output", type=Path, required=True, help="Checkpoint with the domain head merged in")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256, help="Head-only batch; embeddings are precomputed")
    parser.add_argument("--extract-batch", type=int, default=8, help="Images per backbone forward pass")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--class-weighting", action="store_true",
                        help="Weight the loss by inverse domain frequency (helps edited_photoshop)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-images", type=int, default=0, help="Optional cap per split for a quick check")
    return parser.parse_args()


def extract_embeddings(model, manifest: Path, image_size: int, device: torch.device,
                       batch_size: int, workers: int, max_images: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return (embeddings, domain indices) for one manifest, in manifest order."""
    dataset = OracleMixtureDataset(manifest, image_size=image_size, input_mode="hybrid", training=False)
    info = dataset.row_info()
    if max_images:
        dataset.samples = dataset.samples[:max_images]
        info = info[:max_images]
    buckets = [row["bucket"] for row in info]
    unknown = sorted({bucket for bucket in buckets if bucket not in DOMAIN_KEYS})
    if unknown:
        raise SystemExit(f"{manifest}: buckets not in the domain head: {unknown}. "
                         f"Known domains: {list(DOMAIN_KEYS)}")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
    features_out, indices_out, seen = [], [], 0
    model.eval()
    with torch.inference_mode():
        for features, _, _ in loader:
            embeddings = model.forward_penultimate(features.to(device, non_blocking=True))
            features_out.append(embeddings.float().cpu())
            indices_out.extend(DOMAIN_KEYS.index(bucket) for bucket in buckets[seen:seen + len(features)])
            seen += len(features)
    if seen != len(buckets):
        raise SystemExit(f"{manifest}: extracted {seen} embeddings for {len(buckets)} rows")
    return torch.cat(features_out).numpy(), np.asarray(indices_out, dtype=np.int64)


def summarise(name: str, truth: np.ndarray, predicted: np.ndarray) -> dict:
    """Per-domain accuracy and recall with the confusion matrix kept for the record."""
    report = {"n": int(len(truth)), "accuracy": float((truth == predicted).mean()) if len(truth) else None,
              "per_domain": {}, "confusion": {}}
    for index, key in enumerate(DOMAIN_KEYS):
        mask = truth == index
        if not mask.any():
            report["per_domain"][key] = {"n": 0, "recall": None}
            continue
        report["per_domain"][key] = {"n": int(mask.sum()),
                                     "label": DOMAIN_LABELS[key], "kind": DOMAIN_KINDS[key],
                                     "recall": float((predicted[mask] == index).mean())}
        report["confusion"][key] = {DOMAIN_KEYS[other]: int(((predicted[mask] == other)).sum())
                                    for other in range(len(DOMAIN_KEYS))}
    print(f"\n{name}: accuracy {report['accuracy']:.4f} on {report['n']:,} images")
    for key, entry in report["per_domain"].items():
        if entry["n"]:
            print(f"  {DOMAIN_LABELS[key]:<26} recall {entry['recall']:.3f}  (n={entry['n']:,})")
        else:
            print(f"  {DOMAIN_LABELS[key]:<26} no images in this split")
    return report


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    image_size = int(config.get("image_size", 224))
    model = build_model(config, load_pretrained=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    print(f"Checkpoint: {args.checkpoint} (epoch {checkpoint.get('epoch')}) -> {args.device}")

    splits = {}
    for name, manifest in (("train", args.train), ("val", args.val), ("test", args.test)):
        if manifest is None:
            continue
        print(f"Extracting {name} embeddings from {manifest} ...", flush=True)
        embeddings, targets = extract_embeddings(
            model, manifest, image_size, device, args.extract_batch, args.workers, args.max_images)
        splits[name] = (embeddings, targets)
        counts = np.bincount(targets, minlength=len(DOMAIN_KEYS))
        print(f"  {name}: {len(targets):,} images · " +
              ", ".join(f"{DOMAIN_KEYS[i]}={counts[i]}" for i in range(len(DOMAIN_KEYS))))
    if "train" not in splits or "val" not in splits:
        raise SystemExit("Both --train and --val are required")

    train_x, train_y = splits["train"]
    val_x, val_y = splits["val"]

    counts = np.bincount(train_y, minlength=len(DOMAIN_KEYS)).astype(np.float64)
    class_weights = None
    if args.class_weighting:
        weights = np.where(counts > 0, counts.sum() / np.maximum(counts, 1), 0.0)
        class_weights = torch.tensor(weights / max(weights[counts > 0].mean(), 1e-9),
                                     dtype=torch.float32, device=device)
        print("Class weights:", {DOMAIN_KEYS[i]: round(float(class_weights[i]), 3)
                                 for i in range(len(DOMAIN_KEYS))})

    head = OracleDomainHead(in_features=train_x.shape[1], num_domains=len(DOMAIN_KEYS),
                            hidden=args.hidden, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    train_loader = DataLoader(TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
                              batch_size=args.batch_size, shuffle=True)
    val_x_tensor, val_y_tensor = torch.from_numpy(val_x), torch.from_numpy(val_y)

    best_state, best_score, best_epoch = None, -1.0, 0
    for epoch in range(1, args.epochs + 1):
        head.train()
        total, seen = 0.0, 0
        for features, targets in train_loader:
            features, targets = features.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(features), targets)
            loss.backward()
            optimizer.step()
            total += float(loss) * len(targets)
            seen += len(targets)
        head.eval()
        with torch.inference_mode():
            predictions = head(val_x_tensor.to(device)).argmax(dim=1).cpu()
        recall = np.nanmean([((predictions[val_y == i] == i).float().mean().item())
                             if (val_y == i).any() else np.nan for i in range(len(DOMAIN_KEYS))])
        accuracy = float((predictions.numpy() == val_y).mean())
        if recall > best_score:
            # Cast to Python floats: numpy scalars break torch.load(weights_only=True),
            # which is how the demo API and the HF Space load a checkpoint.
            best_score, best_epoch = float(recall), int(epoch)
            best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
        print(f"epoch {epoch:02d}  loss {total / max(seen, 1):.4f}  val acc {accuracy:.4f}  "
              f"val macro recall {recall:.4f}", flush=True)

    head.load_state_dict(best_state or head.state_dict())
    head.eval()
    print(f"Best epoch {best_epoch} (val macro recall {best_score:.4f})")

    head.to(device)
    with torch.inference_mode():
        val_predictions = head(val_x_tensor.to(device)).argmax(dim=1).cpu().numpy()
    metrics = {"validation": summarise("Validation", val_y, val_predictions),
               "train_counts": {DOMAIN_KEYS[i]: int(counts[i]) for i in range(len(DOMAIN_KEYS))},
               "best_epoch": int(best_epoch), "val_macro_recall": float(best_score),
               "aggregation": "mean embedding across the full-frame and crop views"}
    if "test" in splits:
        test_x, test_y = splits["test"]
        with torch.inference_mode():
            test_predictions = head(torch.from_numpy(test_x).to(device)).argmax(dim=1).cpu().numpy()
        metrics["test"] = summarise("Test", test_y, test_predictions)

    payload = dict(checkpoint)
    payload["domain_head"] = {key: value.cpu() for key, value in head.state_dict().items()}
    payload["domain_labels"] = list(DOMAIN_KEYS)
    payload["domain_head_config"] = {"in_features": int(train_x.shape[1]), "hidden": int(args.hidden),
                                     "dropout": float(args.dropout),
                                     "aggregation": metrics["aggregation"]}
    payload["domain_metrics"] = metrics
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    metrics_path = args.output.with_name(args.output.stem + ".domain_metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print(f"\nCheckpoint with domain head: {args.output}")
    print(f"Domain metrics: {metrics_path}")


if __name__ == "__main__":
    main()
