"""Evaluate a saved Oracle checkpoint on a Hugging Face test split.

This loads the model and validation-selected threshold from the checkpoint,
then performs one streaming pass over the requested split without fitting or
updating anything on that split.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from oracle import build_model
from train_hf import evaluate, load_stream


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--split", default="test", help="Untouched Hub split to evaluate")
    parser.add_argument("--output", type=Path, default=Path("test_metrics.json"))
    parser.add_argument("--max-eval-examples", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--token", default=None,
                        help="Optional HF token; otherwise reads HF_TOKEN from environment")
    args = parser.parse_args()
    if min(args.max_eval_examples, args.batch_size) < 1:
        parser.error("max-eval-examples and batch-size must be positive")

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = checkpoint["config"]
    dataset_id = config.get("dataset")
    if not dataset_id:
        parser.error("checkpoint config has no dataset ID; this checkpoint cannot identify its Hub source")

    model = build_model(config, load_pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])

    token = args.token or os.environ.get("HF_TOKEN")
    stream = load_stream(
        dataset_id=dataset_id,
        config=config.get("config"),
        split=args.split,
        token=token,
        image_column=config["image_column"],
        label_column=config["label_column"],
        image_size=int(config["image_size"]),
        input_mode=config["input_mode"],
        real_label=config["real_label"],
        fake_label=config["fake_label"],
        training=False,
        seed=int(config.get("seed", 42)),
        shuffle=True,
        shuffle_buffer=int(config.get("eval_shuffle_buffer", 50_000)),
    )
    loader = DataLoader(stream, batch_size=args.batch_size, num_workers=0,
                        pin_memory=device.type == "cuda")
    result = evaluate(model, loader, device, args.max_eval_examples,
                      threshold=float(checkpoint["validation_threshold"]))
    result.update({
        "checkpoint": str(args.checkpoint),
        "dataset": dataset_id,
        "split": args.split,
        "threshold_from_validation": float(checkpoint["validation_threshold"]),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "warning": "Valid only if this split was held out by source video/identity and was not used for model selection.",
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved metrics: {args.output}")


if __name__ == "__main__":
    main()
