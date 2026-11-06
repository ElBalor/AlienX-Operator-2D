"""Overfit a tiny synthetic task to verify hybrid Oracle training on CUDA.

This is a hardware/pipeline smoke check only. It is not a deepfake benchmark.
"""

from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader, TensorDataset

from oracle import OracleHybridDetector


def make_examples(count: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    labels = torch.arange(count) % 2
    order = torch.randperm(count, generator=generator)
    labels = labels[order]
    rgb = torch.rand((count, 3, 224, 224), generator=generator) * 0.25 + 0.35
    for index, label in enumerate(labels.tolist()):
        # A simple, reproducible color-texture signal checks that gradients flow
        # through the pretrained RGB pyramid and the forensic/ISN fusion head.
        y0 = 48 + (index % 3) * 32
        x0 = 48 + (index % 4) * 24
        channel = 2 if label == 1 else 0
        rgb[index, channel, y0:y0 + 32, x0:x0 + 32] += 0.55
        rgb[index].clamp_(0.0, 1.0)
    forensic = torch.randn((count, 6, 224, 224), generator=generator) * 0.1
    return torch.cat((rgb, forensic), dim=1), labels.long()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; this check is specifically for the local GPU")
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)}; VRAM: "
          f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GiB")
    torch.manual_seed(7)
    train_x, train_y = make_examples(64, 11)
    val_x, val_y = make_examples(32, 23)
    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=args.batch_size,
                              shuffle=True, generator=torch.Generator().manual_seed(31))
    val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=args.batch_size, shuffle=False)
    model = OracleHybridDetector(pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameter_groups(head_lr=3e-4, backbone_lr=3e-5),
                                  weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, correct, seen = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += int((logits.argmax(dim=1) == y).sum())
            seen += len(y)
        model.eval()
        val_correct, val_seen = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                logits = model(x.to(device))
                val_correct += int((logits.argmax(dim=1).cpu() == y).sum())
                val_seen += len(y)
        print(f"epoch={epoch:02d}/{args.epochs} train_loss={loss_sum / seen:.4f} "
              f"train_acc={correct / seen:.3f} val_acc={val_correct / val_seen:.3f} "
              f"gpu_peak={torch.cuda.max_memory_allocated() / 1024**3:.2f}GiB", flush=True)
    print("SMOKE CHECK ONLY: synthetic data; these scores say nothing about deepfake detection quality.")


if __name__ == "__main__":
    main()
