"""Metrics used to check BirdCODE on the BirdSet test clips.

The definitions follow the BirdSet clip-evaluation code shipped with BirdCODE:
Top-k accuracy is computed only on clips with at least one ground-truth label
and is "hit if any of the top-k classes is in the ground-truth set". Macro AP
is the mean average precision over classes that have at least one positive in
the evaluated sample.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score


def topk_accuracy(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Top-k accuracy on labelled clips (rows with an empty label set are skipped)."""
    y_true = np.asarray(y_true, dtype=bool)
    scores = np.asarray(scores)
    labelled = y_true.any(axis=1)
    if not labelled.any():
        return float("nan")
    k = min(int(k), scores.shape[1])
    top = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    hits = y_true[np.arange(len(y_true))[:, None], top].any(axis=1)
    return float(hits[labelled].mean())


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion (better for small n)."""
    if total == 0:
        return float("nan"), float("nan")
    p = successes / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    margin = z * np.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denom
    return float(max(0.0, centre - margin)), float(min(1.0, centre + margin))


def compute_clip_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    min_ap_support: int = 1,
) -> dict[str, Any]:
    """Compute top-k accuracy, macro AP and a few diagnostic statistics.

    Parameters
    ----------
    y_true:
        Binary multi-hot matrix ``(n_clips, n_classes)``. Rows with no positive
        labels are allowed and treated as "no-call" rows.
    scores:
        Model scores ``(n_clips, n_classes)`` aligned with ``y_true`` columns.
    min_ap_support:
        Only classes with at least this many positive clips contribute to the
        macro AP. Use 1 for the sample-level AP and 5 for a more conservative
        ``AP@5`` estimate.
    """
    y_true = np.asarray(y_true, dtype=bool)
    scores = np.asarray(scores, dtype=np.float32)
    if y_true.shape != scores.shape:
        raise ValueError(f"Формы не совпадают: y_true={y_true.shape}, scores={scores.shape}")

    n_clips, n_classes = y_true.shape
    labelled = y_true.any(axis=1)
    n_labelled = int(labelled.sum())
    n_no_call = int(n_clips - n_labelled)

    top1 = topk_accuracy(y_true, scores, 1)
    top3 = topk_accuracy(y_true, scores, 3)
    top5 = topk_accuracy(y_true, scores, 5)
    correct_top1 = int(round(top1 * n_labelled)) if n_labelled else 0
    ci_low, ci_high = wilson_interval(correct_top1, n_labelled)

    # Macro AP: one-vs-rest average precision for every sufficiently supported
    # class. A class needs at least one positive and one negative row.
    per_class_ap: dict[str, float] = {}
    support: dict[str, int] = {}
    for j in range(n_classes):
        positives = int(y_true[:, j].sum())
        support[str(j)] = positives
        if positives >= min_ap_support and positives < n_clips:
            per_class_ap[str(j)] = float(average_precision_score(y_true[:, j], scores[:, j]))
    macro_ap = float(np.mean(list(per_class_ap.values()))) if per_class_ap else float("nan")

    # A "no-call" clip has no labelled species. At the detection threshold 0.5
    # any positive class counts as a false alarm; this is a secondary diagnostic,
    # not part of the official Top-k metric.
    no_call_max = scores[~labelled].max(axis=1) if n_no_call else np.array([], dtype=np.float32)
    no_call_fpr_at_050 = float((no_call_max >= 0.5).mean()) if n_no_call else float("nan")

    return {
        "n_clips": n_clips,
        "n_labelled": n_labelled,
        "n_no_call": n_no_call,
        "n_classes": n_classes,
        "top1_accuracy": top1,
        "top3_accuracy": top3,
        "top5_accuracy": top5,
        "top1_correct": correct_top1,
        "top1_ci95_low": ci_low,
        "top1_ci95_high": ci_high,
        "macro_ap": macro_ap,
        "macro_ap_classes": len(per_class_ap),
        "no_call_fpr_at_0.5": no_call_fpr_at_050,
        "no_call_mean_max_score": float(no_call_max.mean()) if n_no_call else float("nan"),
        "per_class_ap": per_class_ap,
        "support": support,
    }
