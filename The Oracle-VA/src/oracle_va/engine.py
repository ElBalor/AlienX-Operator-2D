"""Shared training/evaluation helpers for reproducible Oracle-VA runs."""

from __future__ import annotations

import random
import sys
from typing import Any

import numpy as np
import torch


HEADS = ("video", "audio", "joint")


def seed_everything(seed: int, *, use_cuda: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    # Seed CPU initialization first (model weights are created on CPU).
    torch.random.default_generator.manual_seed(seed)
    if use_cuda:
        # Windows WDDM can stall while lazily initializing CUDA generators.
        # Colab/Linux uses fully seeded CUDA RNGs; on Windows weights remain
        # seeded and CUDA dropout RNG uses the runtime's default generator.
        if sys.platform != "win32":
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def choose_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Choose a Youden/balanced-accuracy threshold on validation scores only."""
    labels = labels.astype(np.int64, copy=False)
    scores = scores.astype(np.float64, copy=False)
    positives = int((labels == 1).sum())
    negatives = int((labels == 0).sum())
    if not positives or not negatives:
        raise ValueError("Threshold selection needs both classes")
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores, sorted_labels = scores[order], labels[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(scores) - 1]
    true_positives = np.cumsum(sorted_labels)[ends]
    false_positives = (ends + 1) - true_positives
    balanced = (true_positives / positives + 1.0 - false_positives / negatives) / 2.0
    best = np.flatnonzero(balanced == balanced.max())
    selected = sorted_scores[ends][best]
    return float(selected[np.argmin(np.abs(selected - 0.5))])


def _roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Mann-Whitney ROC AUC with average ranks for tied scores."""
    order = np.argsort(scores, kind="mergesort")
    ranked_scores = scores[order]
    ranks = np.arange(1, len(scores) + 1, dtype=np.float64)
    starts = np.r_[0, np.flatnonzero(np.diff(ranked_scores)) + 1]
    ends = np.r_[starts[1:], len(scores)]
    for start, end in zip(starts, ends):
        if end - start > 1:
            ranks[start:end] = (start + 1 + end) / 2.0
    positive_count = int((labels == 1).sum())
    negative_count = len(labels) - positive_count
    positive_rank_sum = float(ranks[labels[order] == 1].sum())
    return (positive_rank_sum - positive_count * (positive_count + 1) / 2.0) / (
        positive_count * negative_count
    )


def summarize(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    labels = labels.astype(np.int64, copy=False)
    scores = scores.astype(np.float64, copy=False)
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Each evaluated head needs examples from both classes")
    predictions = (scores >= threshold).astype(np.int64)
    tn = int(((labels == 0) & (predictions == 0)).sum())
    fp = int(((labels == 0) & (predictions == 1)).sum())
    fn = int(((labels == 1) & (predictions == 0)).sum())
    tp = int(((labels == 1) & (predictions == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    tnr = tn / (tn + fp)
    return {
        "n": int(labels.size),
        "real": int((labels == 0).sum()),
        "fake": int((labels == 1).sum()),
        "roc_auc": float(_roc_auc(labels, scores)),
        "threshold": float(threshold),
        "accuracy": float((tn + tp) / len(labels)),
        "balanced_accuracy": float((recall + tnr) / 2.0),
        "precision_fake": float(precision),
        "recall_fake": float(recall),
        "f1_fake": float(f1),
        "confusion_matrix_real_fake": [[tn, fp], [fn, tp]],
    }


def collect_scores(model: torch.nn.Module, loader, device: torch.device,
                   amp: bool = False) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    model.eval()
    targets = {head: [] for head in HEADS}
    scores = {head: [] for head in HEADS}
    with torch.inference_mode():
        for batch in loader:
            video = batch["video"].to(device, non_blocking=True)
            audio = batch["audio"].to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16,
                                enabled=(amp and device.type == "cuda")):
                logits = model(video=video, audio=audio)
            for head in HEADS:
                targets[head].append(batch[f"{head}_label"].cpu().numpy().astype(np.int64))
                scores[head].append(torch.sigmoid(logits[f"{head}_logit"].float())
                                    .cpu().numpy().astype(np.float64))
    return {head: (np.concatenate(targets[head]), np.concatenate(scores[head]))
            for head in HEADS}
