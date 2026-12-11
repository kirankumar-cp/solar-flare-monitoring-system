"""Train a validated one-hour flare-risk model from authentic stored records."""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
from sklearn.ensemble import RandomForestClassifier

from backend import database as database_module
from backend.config import PROJECT_ROOT
from backend.database import DatabaseError
from ml.evaluate_model import (
    EvaluationDataError,
    MAX_TEST_FALSE_POSITIVE_RATE,
    MAX_VALIDATION_AUC_GAP,
    MAX_VALIDATION_F1_GAP,
    MAX_VALIDATION_FALSE_POSITIVE_RATE,
    MINIMUM_PER_CLASS_PER_SPLIT,
    MIN_TEST_PRECISION,
    MIN_VALIDATION_PRECISION,
    calculate_metrics,
    chronological_split,
    validation_gate_checks,
)
from ml.features import (
    FEATURE_NAMES,
    FEATURE_HISTORY_MINUTES,
    MODEL_ARTIFACT_VERSION,
    MINIMUM_FLARE_CLASS,
    PREDICTION_HORIZON_MINUTES,
    TrainingDataError,
    build_labeled_dataset,
    feature_matrix,
    parse_utc_datetime,
)

MODEL_PATH = PROJECT_ROOT / "models" / "flare_risk_model.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "flare_model_metrics.json"
def _write_json_atomically(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary_path, path)


def train_from_records(
    observations: list[dict[str, Any]],
    events: list[dict[str, Any]],
    *,
    coverage_start: datetime,
    coverage_end: datetime,
    coverage_verified: bool = False,
    coverage_source: str | None = None,
    coverage_verification_note: str | None = None,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> dict[str, Any]:
    """Train and persist only when verified chronological data is sufficient."""
    normalized_coverage_start = parse_utc_datetime(coverage_start)
    normalized_coverage_end = parse_utc_datetime(coverage_end)
    if (
        normalized_coverage_start is None
        or normalized_coverage_end is None
        or normalized_coverage_start >= normalized_coverage_end
    ):
        return {
            "status": "unavailable",
            "reason": "A valid increasing UTC coverage interval is required.",
            "sample_count": 0,
        }
    coverage_start = normalized_coverage_start
    coverage_end = normalized_coverage_end
    try:
        rows = build_labeled_dataset(
            observations,
            events,
            coverage_start=coverage_start,
            coverage_end=coverage_end,
            horizon_minutes=PREDICTION_HORIZON_MINUTES,
            coverage_verified=coverage_verified,
            coverage_source=coverage_source,
            coverage_verification_note=coverage_verification_note,
        )
        train_rows, validation_rows, test_rows = chronological_split(
            rows, minimum_per_class=MINIMUM_PER_CLASS_PER_SPLIT
        )
    except TrainingDataError as exc:
        return {
            "status": "unavailable",
            "reason": str(exc),
            "sample_count": 0,
        }
    except EvaluationDataError as exc:
        return {
            "status": "unavailable",
            "reason": str(exc),
            "sample_count": len(rows),
        }

    x_train = feature_matrix(train_rows)
    y_train = [row["label"] for row in train_rows]
    x_validation = feature_matrix(validation_rows)
    y_validation = [row["label"] for row in validation_rows]
    x_test = feature_matrix(test_rows)
    y_test = [row["label"] for row in test_rows]

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)

    train_predictions = model.predict(x_train).tolist()
    train_scores = model.predict_proba(x_train)[:, 1].tolist()
    validation_predictions = model.predict(x_validation).tolist()
    validation_scores = model.predict_proba(x_validation)[:, 1].tolist()
    test_predictions = model.predict(x_test).tolist()
    test_scores = model.predict_proba(x_test)[:, 1].tolist()
    try:
        train_metrics = calculate_metrics(y_train, train_predictions, train_scores)
        validation_metrics = calculate_metrics(
            y_validation, validation_predictions, validation_scores
        )
        test_metrics = calculate_metrics(y_test, test_predictions, test_scores)
    except EvaluationDataError as exc:
        return {
            "status": "unavailable",
            "reason": str(exc),
            "sample_count": len(rows),
        }

    overfit_gaps = {
        "f1_score": train_metrics["f1_score"] - validation_metrics["f1_score"],
        "roc_auc": (
            train_metrics["roc_auc"] - validation_metrics["roc_auc"]
            if train_metrics["roc_auc"] is not None
            and validation_metrics["roc_auc"] is not None
            else None
        ),
    }
    overfitting_detected = (
        overfit_gaps["f1_score"] > MAX_VALIDATION_F1_GAP
        or (
            overfit_gaps["roc_auc"] is not None
            and overfit_gaps["roc_auc"] > MAX_VALIDATION_AUC_GAP
        )
    )
    validation_checks = validation_gate_checks(validation_metrics, test_metrics)
    validation_passed = not overfitting_detected and all(validation_checks.values())
    labeled_timestamps = [row["observed_at"] for row in rows]
    training_metadata = {
        "coverage_start": coverage_start.isoformat(),
        "coverage_end": coverage_end.isoformat(),
        "coverage_source": coverage_source,
        "coverage_verification_note": coverage_verification_note,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "train_samples": len(train_rows),
        "train_positive_count": sum(y_train),
        "train_negative_count": len(y_train) - sum(y_train),
        "train_positive_to_negative_ratio": (
            sum(y_train) / (len(y_train) - sum(y_train))
        ),
        "validation_samples": len(validation_rows),
        "validation_positive_count": sum(y_validation),
        "validation_negative_count": len(y_validation) - sum(y_validation),
        "test_samples": len(test_rows),
        "test_positive_count": sum(y_test),
        "test_negative_count": len(y_test) - sum(y_test),
        "random_seed": 42,
        "model_parameters": {
            "n_estimators": 300,
            "max_depth": 8,
            "min_samples_leaf": 2,
            "class_weight": "balanced",
        },
        "labeled_sample_count": len(rows),
        "labeled_positive_count": sum(row["label"] for row in rows),
        "labeled_negative_count": len(rows) - sum(row["label"] for row in rows),
        "dataset_coverage": {
            "first_labeled_observation": min(labeled_timestamps).isoformat(),
            "last_labeled_observation": max(labeled_timestamps).isoformat(),
            "verified_event_catalog_source": coverage_source,
            "event_coverage_verified": coverage_verified,
            "event_coverage_verification_note": coverage_verification_note,
        },
    }
    evaluation_metadata = {
        "split_method": "chronological 60/20/20",
        "prediction_horizon_minutes": PREDICTION_HORIZON_MINUTES,
        "boundary_embargo_minutes": PREDICTION_HORIZON_MINUTES,
        "feature_history_minutes": FEATURE_HISTORY_MINUTES,
        "minimum_qualifying_flare_class": MINIMUM_FLARE_CLASS,
        "minimum_samples_per_class_per_split": MINIMUM_PER_CLASS_PER_SPLIT,
        "overfitting_detected": overfitting_detected,
        "overfitting_metric_gaps": overfit_gaps,
        "overfitting_thresholds": {
            "f1_score": MAX_VALIDATION_F1_GAP,
            "roc_auc": MAX_VALIDATION_AUC_GAP,
        },
        "validation_checks": validation_checks,
        "validation_thresholds": {
            "maximum_validation_false_positive_rate": (
                MAX_VALIDATION_FALSE_POSITIVE_RATE
            ),
            "maximum_test_false_positive_rate": MAX_TEST_FALSE_POSITIVE_RATE,
            "minimum_validation_precision": MIN_VALIDATION_PRECISION,
            "minimum_test_precision": MIN_TEST_PRECISION,
            "minimum_test_f1_score": 0.0,
            "minimum_test_roc_auc_exclusive": 0.5,
            "test_average_precision_must_exceed_class_prevalence": True,
        },
    }
    metrics = {
        "status": "available" if validation_passed else "not_validated",
        "validated": validation_passed,
        "model": "RandomForestClassifier",
        "prediction_horizon_minutes": PREDICTION_HORIZON_MINUTES,
        "feature_names": list(FEATURE_NAMES),
        "training": train_metrics,
        "validation": validation_metrics,
        "test": test_metrics,
        "class_imbalance": {
            split_name: {
                "positive_count": split_metrics["positive_count"],
                "negative_count": split_metrics["negative_count"],
                "positive_to_negative_ratio": split_metrics[
                    "positive_to_negative_ratio"
                ],
            }
            for split_name, split_metrics in (
                ("train", train_metrics),
                ("validation", validation_metrics),
                ("test", test_metrics),
            )
        },
        "chronological_split": {
            "train_samples": len(train_rows),
            "validation_samples": len(validation_rows),
            "test_samples": len(test_rows),
        },
        "dataset_coverage": training_metadata["dataset_coverage"],
        "overfitting": evaluation_metadata,
        "coverage_start": coverage_start.isoformat(),
        "coverage_end": coverage_end.isoformat(),
        "trained_at": training_metadata["trained_at"],
    }
    if not validation_passed:
        failed_checks = [
            name for name, passed in validation_checks.items() if not passed
        ]
        if overfitting_detected:
            failed_checks.append("overfitting_gap")
        metrics["reason"] = (
            "Validation requirements were not met; no model artifact was saved. "
            f"Failed checks: {', '.join(failed_checks)}."
        )
        return metrics

    artifact = {
        "artifact_version": MODEL_ARTIFACT_VERSION,
        "model": model,
        "validated": True,
        "validation_status": "validated",
        "feature_names": list(FEATURE_NAMES),
        "horizon_minutes": PREDICTION_HORIZON_MINUTES,
        "training_metadata": training_metadata,
        "dataset_coverage": training_metadata["dataset_coverage"],
        "evaluation_metadata": evaluation_metadata,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "probability_calibrated": False,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_model_path = model_path.with_suffix(model_path.suffix + ".tmp")
    joblib.dump(artifact, temporary_model_path)
    os.replace(temporary_model_path, model_path)

    _write_json_atomically(metrics_path, metrics)
    return metrics


def train_from_database(
    *,
    coverage_start: datetime,
    coverage_end: datetime,
    coverage_verified: bool = False,
    coverage_source: str | None = None,
    coverage_verification_note: str | None = None,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> dict[str, Any]:
    """Load authentic stored NOAA observations and trusted flare events."""
    try:
        database_module.database.connect()
        observations, events = database_module.database.get_training_records()
    except DatabaseError as exc:
        return {
            "status": "unavailable",
            "reason": f"Could not load authentic training data: {exc}",
            "sample_count": 0,
        }

    return train_from_records(
        observations,
        events,
        coverage_start=coverage_start,
        coverage_end=coverage_end,
        coverage_verified=coverage_verified,
        coverage_source=coverage_source,
        coverage_verification_note=coverage_verification_note,
        model_path=model_path,
        metrics_path=metrics_path,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Train only from authentic data and a manually verified event-catalog "
            "coverage manifest."
        )
    )
    parser.add_argument("--coverage-start", required=True, help="ISO-8601 UTC timestamp")
    parser.add_argument("--coverage-end", required=True, help="ISO-8601 UTC timestamp")
    parser.add_argument(
        "--event-coverage-manifest",
        type=Path,
        required=True,
        help="JSON file documenting complete authoritative event-catalog coverage.",
    )
    args = parser.parse_args()
    coverage_start = _parse_cli_timestamp(args.coverage_start)
    coverage_end = _parse_cli_timestamp(args.coverage_end)
    if coverage_start is None or coverage_end is None:
        parser.error("Coverage start/end must be valid ISO-8601 timestamps.")
    try:
        manifest = json.loads(args.event_coverage_manifest.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("Manifest must be a JSON object.")
        manifest_start = _parse_cli_timestamp(manifest.get("coverage_start"))
        manifest_end = _parse_cli_timestamp(manifest.get("coverage_end"))
        verification_note = manifest.get("verification_note")
        if not isinstance(verification_note, str):
            raise ValueError("verification_note must be a non-empty string.")
        verification_note = verification_note.strip()
        if (
            manifest.get("coverage_complete") is not True
            or manifest.get("source") not in {"NASA DONKI", "NOAA SWPC"}
            or not verification_note
            or manifest_start is None
            or manifest_end is None
            or manifest_start > coverage_start
            or manifest_end < coverage_end
        ):
            raise ValueError("Manifest does not verify the requested full interval.")
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        parser.error(f"Invalid event coverage manifest: {exc}")

    result = train_from_database(
        coverage_start=coverage_start,
        coverage_end=coverage_end,
        coverage_verified=True,
        coverage_source=manifest["source"],
        coverage_verification_note=verification_note,
    )
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "available" else 1


def _parse_cli_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


if __name__ == "__main__":
    raise SystemExit(main())
