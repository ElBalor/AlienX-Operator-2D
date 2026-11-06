"""Metrics shared by the fine-tune trainer and the recalibration script."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

from . import REPORT_BUCKETS


def binary_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    """Report both classes when present, class-conditional rates when not.

    A synthetic bucket contains only fakes and a real bucket only real images,
    so balanced accuracy, precision and AUC are undefined there. Those fields
    are ``None`` rather than a number computed on a single class.
    """
    predicted = probabilities >= threshold
    real, fake = labels == 0, labels == 1
    both_classes = bool(real.any() and fake.any())
    result: dict = {"n": int(len(labels)), "threshold": float(threshold),
                    "predicted_fake_fraction": float(predicted.mean()),
                    "roc_auc": float(roc_auc_score(labels, probabilities)) if both_classes else None,
                    "accuracy": float(accuracy_score(labels, predicted))}
    if both_classes:
        result.update({
            "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
            "precision_fake": float(precision_score(labels, predicted, zero_division=0)),
            "recall_fake": float(recall_score(labels, predicted, zero_division=0)),
            "f1_fake": float(f1_score(labels, predicted, zero_division=0)),
            "confusion_matrix_real_fake": confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
        })
    else:
        result.update({"balanced_accuracy": None, "precision_fake": None,
                       "recall_fake": None, "f1_fake": None,
                       "confusion_matrix_real_fake": None})
    if real.any():
        result["false_positive_rate_real"] = float(predicted[real].mean())
        result["mean_fake_probability_on_real"] = float(probabilities[real].mean())
    if fake.any():
        result["true_positive_rate_fake"] = float(predicted[fake].mean())
        result["mean_fake_probability_on_fake"] = float(probabilities[fake].mean())
    return result


def select_threshold(labels: np.ndarray, probabilities: np.ndarray, criterion: str = "fpr",
                     max_fpr: float = 0.10) -> dict:
    """Choose the fake-class cutoff on validation data only.

    ``fpr`` maximises fake recall subject to a hard limit on how often real
    photographs or artwork are flagged — the error that actually damages a
    user. ``youden`` maximises TPR - FPR instead.
    """
    order = np.unique(probabilities)
    candidates = np.concatenate(([0.0], order, [float(order.max()) + 1e-6]))
    real, fake = labels == 0, labels == 1
    if not real.any() or not fake.any():
        raise ValueError("Threshold selection needs both real and fake validation images")
    best = None
    for threshold in candidates:
        predicted = probabilities >= threshold
        tpr = float(predicted[fake].mean())
        fpr = float(predicted[real].mean())
        score = (tpr - fpr) if criterion == "youden" else (tpr if fpr <= max_fpr else -1.0)
        key = (score, -fpr, threshold)
        if best is None or key > best[0]:
            best = (key, float(threshold), tpr, fpr)
    assert best is not None
    _, threshold, tpr, fpr = best
    return {"threshold": threshold, "criterion": criterion, "max_fpr": max_fpr,
            "validation_tpr_fake": tpr, "validation_fpr_real": fpr}


def per_bucket(buckets: list[str], labels: np.ndarray, probabilities: np.ndarray,
               threshold: float) -> dict:
    result = {}
    for bucket in sorted(set(buckets)):
        mask = np.array([name == bucket for name in buckets])
        if not mask.any():
            continue
        result[bucket] = binary_metrics(labels[mask], probabilities[mask], threshold)
    return result


def report_groups(buckets: list[str], labels: np.ndarray, probabilities: np.ndarray,
                  threshold: float) -> dict:
    """The four protocol buckets, plus Photoshop edits reported on their own."""
    result = {}
    bucket_array = np.array(buckets)
    for group, members in REPORT_BUCKETS.items():
        mask = np.isin(bucket_array, members)
        if not mask.any():
            continue
        result[group] = binary_metrics(labels[mask], probabilities[mask], threshold)
        result[group]["buckets"] = list(members)
    return result


def macro_bucket_auc(bucket_metrics: dict) -> float | None:
    values = [entry["roc_auc"] for entry in bucket_metrics.values() if entry.get("roc_auc") is not None]
    return float(np.mean(values)) if values else None


def _auc_against(positive: np.ndarray, negative: np.ndarray) -> float | None:
    """AUC of a one-class bucket against a pooled opposite-class reference."""
    if not len(positive) or not len(negative):
        return None
    labels = np.concatenate([np.ones(len(positive), dtype=np.int64),
                             np.zeros(len(negative), dtype=np.int64)])
    return float(roc_auc_score(labels, np.concatenate([positive, negative])))


def _discrimination_entry(member_labels: np.ndarray, member_probs: np.ndarray,
                          real_pool: np.ndarray, fake_pool: np.ndarray) -> dict:
    entry = {"n": int(len(member_labels)), "real": int((member_labels == 0).sum()),
             "fake": int((member_labels == 1).sum())}
    if len(set(member_labels.tolist())) == 2:
        entry["auc"] = float(roc_auc_score(member_labels, member_probs))
        entry["basis"] = "within-bucket"
    elif (member_labels == 1).all():
        # Synthetic bucket: rank its fakes against the pooled real images.
        entry["auc"] = _auc_against(member_probs, real_pool)
        entry["basis"] = "fake bucket vs pooled real"
    else:
        # Real bucket: rank the pooled fakes against these real images.
        entry["auc"] = _auc_against(fake_pool, member_probs)
        entry["basis"] = "pooled fake vs real bucket"
    return entry


def discrimination(group_names: list[str], labels: np.ndarray, probabilities: np.ndarray) -> dict:
    """Score each bucket even when it contains a single class.

    Synthetic buckets hold only fakes and real buckets only real images, so a
    within-bucket AUC is undefined. Each one-class bucket is therefore ranked
    against the pooled opposite class, which is the only honest per-bucket
    ranking of a one-sided test set.
    """
    real_pool, fake_pool = probabilities[labels == 0], probabilities[labels == 1]
    names = np.array(group_names)
    return {name: _discrimination_entry(labels[names == name], probabilities[names == name],
                                        real_pool, fake_pool)
            for name in sorted(set(group_names))}


def group_discrimination(buckets: list[str], labels: np.ndarray, probabilities: np.ndarray) -> dict:
    real_pool, fake_pool = probabilities[labels == 0], probabilities[labels == 1]
    names = np.array(buckets)
    result = {}
    for group, members in REPORT_BUCKETS.items():
        mask = np.isin(names, members)
        if mask.any():
            result[group] = _discrimination_entry(labels[mask], probabilities[mask],
                                                  real_pool, fake_pool)
    return result


def macro_bucket_score(discrimination_report: dict) -> float | None:
    """Mean per-bucket discrimination AUC, so a large bucket cannot dominate."""
    values = [entry["auc"] for entry in discrimination_report.values() if entry.get("auc") is not None]
    return float(np.mean(values)) if values else None


def summarise(buckets: list[str], labels: np.ndarray, probabilities: np.ndarray,
              threshold: float) -> dict:
    bucket_results = per_bucket(buckets, labels, probabilities, threshold)
    bucket_disc = discrimination(buckets, labels, probabilities)
    return {
        "overall": binary_metrics(labels, probabilities, threshold),
        "buckets": bucket_results,
        "report_groups": report_groups(buckets, labels, probabilities, threshold),
        "bucket_discrimination": bucket_disc,
        "report_discrimination": group_discrimination(buckets, labels, probabilities),
        "macro_bucket_auc": macro_bucket_score(bucket_disc),
    }
