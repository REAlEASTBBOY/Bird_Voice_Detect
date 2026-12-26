"""Run the BirdSet clip-classification check with the pretrained BirdCODE model."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .audio import SAMPLE_RATE, WINDOW_SAMPLES, load_audio, pad_to_length
from .birdset import SPLIT_TITLES, local_audio_path
from .metrics import compute_clip_metrics, wilson_interval
from .paths import ARTIFACTS_DIR, ensure_dir
from .recognizer import MODEL_ID, MODEL_PAPER_URL, MODEL_REVISION, BirdCodeRecognizer


@dataclass
class EvaluationResult:
    """Container returned by :func:`evaluate_manifest`."""

    metrics: dict[str, Any]
    predictions: pd.DataFrame
    per_class_ap: pd.DataFrame
    runtime_seconds: float
    extra: dict[str, Any] = field(default_factory=dict)


def _to_builtin(value: Any) -> Any:
    """Recursively convert numpy scalars to JSON-friendly Python values."""
    if isinstance(value, dict):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _read_split_audio(row: pd.Series | dict, audio_dir: str | Path | None = None) -> np.ndarray:
    """Load one BirdSet 5 s clip as a zero-padded 160 000-sample waveform."""
    path = Path(row["audio_path"]) if "audio_path" in row else local_audio_path(row, audio_dir)
    # The official BirdSet 32 kHz WAVs are already at 32 kHz; the loader is
    # deliberately defensive for custom manifests.
    audio = load_audio(path, sr=SAMPLE_RATE)
    return pad_to_length(audio[:WINDOW_SAMPLES], WINDOW_SAMPLES)


def evaluate_manifest(
    recognizer: BirdCodeRecognizer,
    manifest: pd.DataFrame,
    classes: dict[str, list[str]],
    *,
    batch_size: int = 4,
    chunk_size: int = 16,
    audio_dir: str | Path | None = None,
    verbose: bool = True,
    progress: Callable[[str], None] | None = None,
    design: dict[str, Any] | None = None,
) -> EvaluationResult:
    """Evaluate BirdCODE on a manifest with labelled and no-call BirdSet clips.

    Protocol
    --------
    * Every clip is a 5-second BirdSet ``test_5s`` segment at 32 kHz.
    * Predictions are **remapped to the class vocabulary of the complete
      BirdSet split** (the same closed-set protocol as the upstream
      ``sed-eval`` / ``birdset_clip_eval.yml`` path). An out-of-set bird can
      therefore never win Top-k.
    * Top-k counts a hit when any ground-truth species is among the top-k
      predicted species. Clips with no labels are excluded from Top-k but are
      used as negatives for AP and for the no-call false-alarm diagnostic.
    * Macro AP is computed over classes with at least one positive in this
      sample; AP@5 uses only classes with at least five positive clips.
    """
    started = time.time()
    log = progress or (print if verbose else (lambda *_: None))

    predictions_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    per_split: dict[str, dict[str, Any]] = {}
    overall_parts: list[dict[str, Any]] = []
    missing_all: set[str] = set()
    class_union: set[str] = set()

    for split in sorted(manifest["split"].unique()):
        group = manifest.loc[manifest["split"] == split].reset_index(drop=True)
        target_labels = list(classes[split])
        class_union.update(target_labels)
        label_to_target = {label: i for i, label in enumerate(target_labels)}
        model_label_to_index = {label: i for i, label in enumerate(recognizer.labels)}
        target_to_model = np.array(
            [model_label_to_index.get(label, -1) for label in target_labels], dtype=np.int64
        )
        missing = {label for label, i in zip(target_labels, target_to_model) if i < 0}
        missing_all.update(missing)

        n = len(group)
        target_scores = np.zeros((n, len(target_labels)), dtype=np.float32)
        y_true = np.zeros((n, len(target_labels)), dtype=bool)
        for row_i, (_, row) in enumerate(group.iterrows()):
            for label in row["labels"]:
                if label in label_to_target:
                    y_true[row_i, label_to_target[label]] = True

        log(
            f"{split}: {n} клипов, {int((~group['is_no_call']).sum())} размеченных, "
            f"{len(target_labels)} классов в разметке, {len(missing)} нет в BirdCODE"
        )
        # One forward pass over the split in small chunks. 32 kHz WAV clips
        # from official BirdSet are already 160 000 samples after padding.
        for start in range(0, n, chunk_size):
            chunk = group.iloc[start : start + chunk_size]
            windows = np.stack([_read_split_audio(row, audio_dir) for _, row in chunk.iterrows()])
            full_scores = recognizer.score_windows(windows, batch_size=batch_size)
            available = target_to_model >= 0
            target_scores[start : start + len(chunk), available] = full_scores[
                :, target_to_model[available]
            ]
            if verbose:
                log(f"  {split}: {min(start + chunk_size, n)}/{n}")

        metrics = compute_clip_metrics(y_true, target_scores, min_ap_support=1)
        metrics_ap5 = compute_clip_metrics(y_true, target_scores, min_ap_support=5)
        metrics["macro_ap5"] = metrics_ap5["macro_ap"]
        metrics["macro_ap5_classes"] = metrics_ap5["macro_ap_classes"]
        metrics["split_title"] = _split_title(split)
        metrics["n_classes_in_full_split"] = len(target_labels)
        metrics["n_classes_with_positive_in_sample"] = int((y_true.sum(axis=0) > 0).sum())
        metrics["n_classes_missing_in_model"] = len(missing)
        metrics["missing_classes"] = sorted(missing)
        metrics["gt_coverage"] = (
            float(1.0 - len(missing) / len(target_labels)) if target_labels else float("nan")
        )
        metrics["top3_correct"] = int(round(metrics["top3_accuracy"] * metrics["n_labelled"]))
        metrics["top5_correct"] = int(round(metrics["top5_accuracy"] * metrics["n_labelled"]))
        # Do not store the per-class arrays in the JSON summary; they go to a
        # tidy table below.
        per_class_ap = metrics.pop("per_class_ap")
        support = metrics.pop("support")
        for j, label in enumerate(target_labels):
            per_class_rows.append(
                {
                    "split": split,
                    "class_name": label,
                    "support": int(support[str(j)]),
                    "average_precision": (
                        float(per_class_ap[str(j)]) if str(j) in per_class_ap else np.nan
                    ),
                }
            )

        # Save per-clip results (top-k within the split's target vocabulary).
        for row_i, (_, row) in enumerate(group.iterrows()):
            order = np.argsort(-target_scores[row_i])
            top_indices = order[:5]
            row_labels = list(row["labels"])
            top_labels = [target_labels[j] for j in top_indices]
            top_scores = [float(target_scores[row_i, j]) for j in top_indices]
            correct1 = (
                bool(set(top_labels[:1]) & set(row_labels)) if not bool(row["is_no_call"]) else None
            )
            correct3 = (
                bool(set(top_labels[:3]) & set(row_labels)) if not bool(row["is_no_call"]) else None
            )
            correct5 = (
                bool(set(top_labels[:5]) & set(row_labels)) if not bool(row["is_no_call"]) else None
            )
            predictions_rows.append(
                {
                    "split": split,
                    "id": row["id"],
                    "is_no_call": bool(row["is_no_call"]),
                    "ground_truth": json.dumps(row_labels, ensure_ascii=False),
                    "top1": top_labels[0],
                    "top1_score": top_scores[0],
                    "top3": json.dumps(
                        [{"label": l, "score": s} for l, s in zip(top_labels[:3], top_scores[:3])],
                        ensure_ascii=False,
                    ),
                    "top5": json.dumps(
                        [{"label": l, "score": s} for l, s in zip(top_labels[:5], top_scores[:5])],
                        ensure_ascii=False,
                    ),
                    "correct_at_1": correct1,
                    "correct_at_3": correct3,
                    "correct_at_5": correct5,
                }
            )

        per_split[split] = _to_builtin(metrics)
        overall_parts.append({"split": split, **metrics})
        log(
            f"{split}: Top-1={metrics['top1_accuracy']:.3f}, Top-3={metrics['top3_accuracy']:.3f}, "
            f"macro AP={metrics['macro_ap']:.3f}"
        )

    # Micro-average Top-k across all labelled clips; macro-average AP across
    # the eight splits (each split contributes equally).
    total_labelled = int(sum(p["n_labelled"] for p in overall_parts))
    total_no_call = int(sum(p["n_no_call"] for p in overall_parts))
    total_clips = int(sum(p["n_clips"] for p in overall_parts))

    correct1 = int(sum(p["top1_correct"] for p in overall_parts))
    correct3 = int(sum(p["top3_correct"] for p in overall_parts))
    correct5 = int(sum(p["top5_correct"] for p in overall_parts))
    top1 = correct1 / total_labelled if total_labelled else float("nan")
    top3 = correct3 / total_labelled if total_labelled else float("nan")
    top5 = correct5 / total_labelled if total_labelled else float("nan")
    ci_low, ci_high = wilson_interval(correct1, total_labelled)

    macro_aps = [p["macro_ap"] for p in overall_parts if not np.isnan(p["macro_ap"])]
    macro_ap = float(np.mean(macro_aps)) if macro_aps else float("nan")
    no_call_fp = int(
        sum(round(float(p["no_call_fpr_at_0.5"]) * p["n_no_call"]) for p in overall_parts if p["n_no_call"])
    )
    no_call_max_sum = sum(
        float(p["no_call_mean_max_score"]) * p["n_no_call"]
        for p in overall_parts
        if p["n_no_call"]
    )

    overall = {
        "n_splits": len(overall_parts),
        "n_clips_total": total_clips,
        "n_labelled": total_labelled,
        "n_no_call": total_no_call,
        "top1_accuracy": top1,
        "top3_accuracy": top3,
        "top5_accuracy": top5,
        "top1_correct": correct1,
        "top3_correct": correct3,
        "top5_correct": correct5,
        "top1_ci95_low": ci_low,
        "top1_ci95_high": ci_high,
        "macro_ap_mean_over_splits": macro_ap,
        "no_call_fpr_at_0.5": (no_call_fp / total_no_call) if total_no_call else float("nan"),
        "no_call_mean_max_score": (no_call_max_sum / total_no_call) if total_no_call else float("nan"),
        "n_classes_union": len(class_union),
        "n_classes_missing_in_model": len(missing_all),
        "gt_coverage": (1.0 - len(missing_all) / len(class_union)) if class_union else float("nan"),
    }

    result_metrics = {
        "model": {
            "name": "BirdCODE",
            "hub_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "paper": MODEL_PAPER_URL,
            "license": "MIT",
            "sample_rate": SAMPLE_RATE,
            "window_seconds": 5.0,
            "n_model_classes": len(recognizer.labels),
        },
        "evaluation": {
            "dataset": "BirdSet test_5s",
            "protocol": (
                "5-second clips; predictions remapped to the full class vocabulary of each "
                "BirdSet split; Top-k only on labelled clips; macro AP over supported classes"
            ),
            "evaluated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "runtime_seconds": None,  # filled after the run
            "sampling": "NBP evaluated in full; other seven splits: random labelled clips + no-call clips",
            **(design or {}),
        },
        "overall": _to_builtin(overall),
        "per_split": per_split,
    }

    predictions = pd.DataFrame(predictions_rows)
    per_class_df = pd.DataFrame(per_class_rows)
    runtime = float(time.time() - started)
    result_metrics["evaluation"]["runtime_seconds"] = round(runtime, 1)
    return EvaluationResult(
        metrics=_to_builtin(result_metrics),
        predictions=predictions,
        per_class_ap=per_class_df,
        runtime_seconds=runtime,
    )


def _split_title(split: str) -> str:
    return SPLIT_TITLES.get(split, split)


def save_evaluation(
    result: EvaluationResult,
    *,
    output_dir: str | Path = ARTIFACTS_DIR,
) -> Path:
    """Save the JSON summary and tidy prediction / per-class tables."""
    out = ensure_dir(Path(output_dir))
    metrics_path = out / "birdset_metrics.json"
    metrics_path.write_text(json.dumps(result.metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    result.predictions.to_csv(out / "birdset_predictions.csv", index=False)
    result.per_class_ap.to_csv(out / "birdset_per_class_ap.csv", index=False)
    return metrics_path


def load_metrics(path: str | Path = ARTIFACTS_DIR / "birdset_metrics.json") -> dict[str, Any]:
    """Load the saved BirdSet metrics summary."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
