"""Chronological splits and metrics for flare-risk model evaluation."""

from collections.abc import Sequence
from datetime import timedelta
import math
from typing import Any

from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
    roc_auc_score,
)

from ml.features import PREDICTION_HORIZON_MINUTES

MINIMUM_PER_CLASS_PER_SPLIT = 30
MAX_VALIDATION_F1_GAP = 0.25
MAX_VALIDATION_AUC_GAP = 0.15
MAX_VALIDATION_FALSE_POSITIVE_RATE = 0.10
MAX_TEST_FALSE_POSITIVE_RATE = 0.10
MIN_VALIDATION_PRECISION = 0.50
MIN_TEST_PRECISION = 0.50


class EvaluationDataError(ValueError):
    """Raised when chronological splits do not support honest evaluation."""


def validation_gate_checks(
    validation_metrics: dict[str, Any], test_metrics: dict[str, Any]
) -> dict[str, bool]:
    """Apply the fixed held-out precision, false-alarm, and ranking gates."""
    return {
        "validation_false_positive_rate": (
            validation_metrics["false_positive_rate"] is not None
            and validation_metrics["false_positive_rate"]
            <= MAX_VALIDATION_FALSE_POSITIVE_RATE
        ),
        "test_false_positive_rate": (
            test_metrics["false_positive_rate"] is not None
            and test_metrics["false_positive_rate"] <= MAX_TEST_FALSE_POSITIVE_RATE
        ),
        "validation_precision": (
            validation_metrics["precision"] >= MIN_VALIDATION_PRECISION
        ),
        "test_precision": test_metrics["precision"] >= MIN_TEST_PRECISION,
        "test_f1_score": test_metrics["f1_score"] > 0,
        "test_roc_auc": (
            test_metrics["roc_auc"] is not None and test_metrics["roc_auc"] > 0.5
        ),
        "test_average_precision_above_prevalence": (
            test_metrics["average_precision"] is not None
            and test_metrics["average_precision"]
            > test_metrics["positive_count"] / test_metrics["sample_count"]
        ),
    }


def select_decision_threshold(
    true_labels: Sequence[int],
    decision_scores: Sequence[float],
    *,
    max_false_positive_rate: float = MAX_VALIDATION_FALSE_POSITIVE_RATE,
    min_precision: float = MIN_VALIDATION_PRECISION,
) -> float | None:
    """Choose an F1-maximizing threshold using validation data only."""
    if len(true_labels) == 0 or len(true_labels) != len(decision_scores):
        raise EvaluationDataError("Threshold inputs must have equal, non-empty lengths.")
    if any(
        isinstance(label, bool) or label not in (0, 1)
        for label in true_labels
    ):
        raise EvaluationDataError("Threshold labels must be binary integers.")
    if any(
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not math.isfinite(score)
        for score in decision_scores
    ):
        raise EvaluationDataError("Threshold scores must be finite numbers.")
    if (
        not math.isfinite(max_false_positive_rate)
        or not 0 <= max_false_positive_rate <= 1
        or not math.isfinite(min_precision)
        or not 0 <= min_precision <= 1
    ):
        raise EvaluationDataError("Threshold selection gates must be between zero and one.")

    positive_count = sum(true_labels)
    negative_count = len(true_labels) - positive_count
    if positive_count == 0 or negative_count == 0:
        raise EvaluationDataError("Threshold selection requires both label classes.")

    false_positive_rates, true_positive_rates, thresholds = roc_curve(
        true_labels,
        decision_scores,
        drop_intermediate=False,
    )
    feasible: list[tuple[float, float, float]] = []
    for false_positive_rate, true_positive_rate, threshold in zip(
        false_positive_rates, true_positive_rates, thresholds
    ):
        if not math.isfinite(threshold):
            continue
        true_positive = round(float(true_positive_rate) * positive_count)
        false_positive = round(float(false_positive_rate) * negative_count)
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        if (
            float(false_positive_rate) > max_false_positive_rate
            or precision < min_precision
        ):
            continue
        recall = true_positive / positive_count
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        feasible.append((f1, precision, float(threshold)))
    if not feasible:
        return None
    return max(feasible)[2]


def chronological_split(
    rows: Sequence[dict[str, Any]],
    *,
    minimum_per_class: int = MINIMUM_PER_CLASS_PER_SPLIT,
    horizon_minutes: int = PREDICTION_HORIZON_MINUTES,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split in time order and embargo examples whose labels cross split edges."""
    if (
        len(rows) < 3
        or minimum_per_class < 1
        or isinstance(horizon_minutes, bool)
        or not isinstance(horizon_minutes, int)
        or horizon_minutes < 1
    ):
        raise EvaluationDataError("Not enough labeled examples for chronological splits.")
    ordered = sorted(rows, key=lambda row: row["observed_at"])
    timestamps = sorted({row["observed_at"] for row in ordered})
    if len(timestamps) < 3:
        raise EvaluationDataError("At least three unique timestamps are required.")
    train_boundary = timestamps[int(len(timestamps) * 0.6)]
    test_boundary = timestamps[int(len(timestamps) * 0.8)]
    horizon = timedelta(minutes=horizon_minutes)
    splits = (
        [
            row for row in ordered
            if row["observed_at"] < train_boundary
            if row["observed_at"] + horizon < train_boundary
        ],
        [
            row for row in ordered
            if train_boundary <= row["observed_at"] < test_boundary
            if row["observed_at"] + horizon < test_boundary
        ],
        [row for row in ordered if row["observed_at"] >= test_boundary],
    )
    for name, split in zip(("train", "validation", "test"), splits):
        labels = [row["label"] for row in split]
        if (
            labels.count(0) < minimum_per_class
            or labels.count(1) < minimum_per_class
        ):
            raise EvaluationDataError(
                f"The chronological {name} split needs at least "
                f"{minimum_per_class} positive and negative examples."
            )
    return splits


def calculate_metrics(
    true_labels: Sequence[int],
    predicted_labels: Sequence[int],
    decision_scores: Sequence[float],
    *,
    decision_threshold: float = 0.5,
) -> dict[str, Any]:
    """Calculate classification and ranking metrics without implying calibration."""
    if len(true_labels) == 0 or len(true_labels) != len(predicted_labels):
        raise EvaluationDataError("Metric inputs must have equal, non-empty lengths.")
    if len(true_labels) != len(decision_scores):
        raise EvaluationDataError("Decision scores must align with labels.")
    if any(label not in (0, 1) for label in true_labels) or any(
        label not in (0, 1) for label in predicted_labels
    ):
        raise EvaluationDataError("Labels and predictions must be binary.")
    if any(not isinstance(score, (int, float)) for score in decision_scores):
        raise EvaluationDataError("Decision scores must be numeric.")
    if any(not math.isfinite(score) for score in decision_scores):
        raise EvaluationDataError("Decision scores must be finite.")
    if (
        isinstance(decision_threshold, bool)
        or not isinstance(decision_threshold, (int, float))
        or not math.isfinite(decision_threshold)
    ):
        raise EvaluationDataError("Decision threshold must be a finite number.")

    matrix = confusion_matrix(true_labels, predicted_labels, labels=[0, 1])
    positive_count = sum(true_labels)
    negative_count = len(true_labels) - positive_count
    true_negative, false_positive = matrix[0]
    false_negative, true_positive = matrix[1]
    has_both_classes = positive_count > 0 and negative_count > 0
    return {
        "sample_count": len(true_labels),
        "positive_count": positive_count,
        "negative_count": negative_count,
        "positive_to_negative_ratio": (
            float(positive_count / negative_count) if negative_count else None
        ),
        "precision": float(precision_score(true_labels, predicted_labels, zero_division=0)),
        "recall": float(recall_score(true_labels, predicted_labels, zero_division=0)),
        "f1_score": float(f1_score(true_labels, predicted_labels, zero_division=0)),
        "confusion_matrix": matrix.tolist(),
        "false_positive_rate": (
            float(false_positive / negative_count) if negative_count else None
        ),
        "false_negative_rate": (
            float(false_negative / positive_count) if positive_count else None
        ),
        "roc_auc": (
            float(roc_auc_score(true_labels, decision_scores))
            if has_both_classes
            else None
        ),
        "roc_auc_interpretation": "ranking metric; not a calibrated probability",
        "average_precision": (
            float(average_precision_score(true_labels, decision_scores))
            if has_both_classes
            else None
        ),
        "average_precision_interpretation": (
            "area under the precision-recall curve; not a calibrated probability"
        ),
        "precision_recall": {
            "precision": float(
                precision_score(true_labels, predicted_labels, zero_division=0)
            ),
            "recall": float(recall_score(true_labels, predicted_labels, zero_division=0)),
            "decision_threshold": float(decision_threshold),
        },
        "true_negative": int(true_negative),
        "false_positive": int(false_positive),
        "false_negative": int(false_negative),
        "true_positive": int(true_positive),
    }
