"""Train a GOES flux-threshold model from authentic NCEI observations."""

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
from netCDF4 import Dataset
from sklearn.ensemble import RandomForestClassifier

from backend.config import PROJECT_ROOT
from ml.evaluate_model import (
    MAX_VALIDATION_AUC_GAP,
    MAX_VALIDATION_F1_GAP,
    MAX_VALIDATION_FALSE_POSITIVE_RATE,
    MIN_VALIDATION_PRECISION,
    MINIMUM_PER_CLASS_PER_SPLIT,
    calculate_metrics,
    chronological_split,
    select_decision_threshold,
    validation_gate_checks,
)
from ml.features import (
    FEATURE_NAMES,
    FEATURE_HISTORY_MINUTES,
    MINIMUM_FLARE_FLUX,
    OBSERVED_THRESHOLD_CLASS,
    OBSERVED_THRESHOLD_TARGET_NAME,
    PREDICTION_HORIZON_MINUTES,
    TrainingDataError,
    build_observed_threshold_dataset,
    extract_feature_rows,
    feature_matrix,
)
from ml.import_noaa_history import (
    HistoricalImportError,
    observation_coverage_gaps,
    read_ncei_file,
)

TARGET_NAME = OBSERVED_THRESHOLD_TARGET_NAME
THRESHOLD_CLASS = OBSERVED_THRESHOLD_CLASS
ARTIFACT_VERSION = 2
MODEL_HYPERPARAMETERS = {
    "n_estimators": 300,
    "max_depth": 8,
    "min_samples_leaf": 10,
    "class_weight": "balanced",
    "random_state": 42,
    "n_jobs": -1,
}
MODEL_PATH = PROJECT_ROOT / "models" / "goes_xray_threshold_model.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "goes_xray_threshold_metrics.json"
_SATELLITE_PATTERN = re.compile(r"_g(?P<satellite>\d+)_", re.IGNORECASE)


class ObservedThresholdTrainingError(ValueError):
    """Raised when the NCEI archive cannot support a safe threshold model."""


def load_ncei_observations(
    archive_path: Path, *, satellite: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load one quality-filtered NCEI satellite stream without database writes."""
    if isinstance(satellite, bool) or not isinstance(satellite, int) or satellite < 1:
        raise ObservedThresholdTrainingError("satellite must be a positive GOES number.")
    if not archive_path.exists():
        raise ObservedThresholdTrainingError(
            f"Archive path {archive_path} does not exist."
        )
    files = [archive_path] if archive_path.is_file() else sorted(
        archive_path.rglob("*.nc")
    )
    selected_files = []
    for path in files:
        match = _SATELLITE_PATTERN.search(path.name)
        if match and int(match.group("satellite")) == satellite:
            selected_files.append(path)
    if not selected_files:
        raise ObservedThresholdTrainingError(
            f"No NCEI NetCDF files for GOES-{satellite} were found in {archive_path}."
        )

    start = datetime(1900, 1, 1, tzinfo=timezone.utc)
    end = datetime(2100, 1, 1, tzinfo=timezone.utc)
    observations: list[dict[str, Any]] = []
    skipped = {"missing": 0, "quality_flagged": 0, "outside_interval": 0}
    for path in selected_files:
        try:
            with Dataset(path) as dataset:
                flux_units = str(dataset.variables["xrsb_flux"].units).lower()
                if "w/m2" not in flux_units.replace(" ", ""):
                    raise HistoricalImportError(
                        f"{path.name} has unexpected xrsb_flux units {flux_units!r}."
                    )
            records, counts = read_ncei_file(path, start=start, end=end)
        except (HistoricalImportError, OSError, KeyError, AttributeError) as exc:
            raise ObservedThresholdTrainingError(
                f"Could not validate {path.name}: {exc}"
            ) from exc
        observations.extend(records)
        for key in skipped:
            skipped[key] += counts[key]

    if not observations:
        raise ObservedThresholdTrainingError(
            f"GOES-{satellite} has no quality-flag-zero finite flux records."
        )
    timestamps = [item["observed_at"] for item in observations]
    return observations, {
        "satellite": satellite,
        "files_read": len(selected_files),
        "valid_observation_count": len(observations),
        "first_valid_observation": min(timestamps).isoformat(),
        "last_valid_observation": max(timestamps).isoformat(),
        "skipped_missing": skipped["missing"],
        "skipped_quality_flagged": skipped["quality_flagged"],
        "observation_gap_count": len(observation_coverage_gaps(timestamps)),
    }


def _class_distribution(rows: list[dict[str, Any]]) -> dict[str, int]:
    positives = sum(row["label"] for row in rows)
    return {
        "samples": len(rows),
        "positive": positives,
        "negative": len(rows) - positives,
    }


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary_path, path)


def train_observed_threshold_model(
    observations: list[dict[str, Any]],
    *,
    satellite: int,
    source_summary: dict[str, Any] | None = None,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> dict[str, Any]:
    """Evaluate the model against persistence and save only a held-out winner."""
    try:
        feature_history_row_count = len(extract_feature_rows(observations))
        rows = build_observed_threshold_dataset(
            observations,
            threshold=MINIMUM_FLARE_FLUX,
            satellite=satellite,
        )
        train_rows, validation_rows, test_rows = chronological_split(
            rows, minimum_per_class=MINIMUM_PER_CLASS_PER_SPLIT
        )
    except TrainingDataError as exc:
        return {"status": "unavailable", "reason": str(exc), "sample_count": 0}
    except ValueError as exc:
        return {"status": "unavailable", "reason": str(exc), "sample_count": 0}

    model = RandomForestClassifier(**MODEL_HYPERPARAMETERS)
    model.fit(
        feature_matrix(train_rows),
        [row["label"] for row in train_rows],
    )

    validation_labels = [row["label"] for row in validation_rows]
    validation_scores = model.predict_proba(feature_matrix(validation_rows))[:, 1]
    selected_threshold = select_decision_threshold(
        validation_labels,
        validation_scores.tolist(),
    )
    decision_threshold = selected_threshold if selected_threshold is not None else 0.5

    split_results: dict[str, dict[str, Any]] = {}
    for name, split in (
        ("training", train_rows),
        ("validation", validation_rows),
        ("test", test_rows),
    ):
        labels = [row["label"] for row in split]
        if name == "validation":
            scores = validation_scores.tolist()
        else:
            scores = model.predict_proba(feature_matrix(split))[:, 1].tolist()
        predictions = [int(score >= decision_threshold) for score in scores]
        rf_metrics = calculate_metrics(
            labels,
            predictions,
            scores,
            decision_threshold=decision_threshold,
        )
        persistence_predictions = [
            int(row["features"]["flux_w_m2"] >= MINIMUM_FLARE_FLUX)
            for row in split
        ]
        persistence_scores = [
            row["features"]["flux_w_m2"] for row in split
        ]
        persistence_metrics = calculate_metrics(
            labels, persistence_predictions, persistence_scores
        )
        persistence_metrics["precision_recall"]["decision_threshold"] = (
            MINIMUM_FLARE_FLUX
        )
        split_results[name] = {
            "class_distribution": _class_distribution(split),
            "random_forest": rf_metrics,
            "persistence": persistence_metrics,
        }

    training_metrics = split_results["training"]["random_forest"]
    validation_metrics = split_results["validation"]["random_forest"]
    test_metrics = split_results["test"]["random_forest"]
    validation_checks = validation_gate_checks(validation_metrics, test_metrics)
    validation_checks["decision_threshold_selected_on_validation"] = (
        selected_threshold is not None
    )
    validation_checks["beats_persistence_f1_on_validation"] = (
        validation_metrics["f1_score"]
        > split_results["validation"]["persistence"]["f1_score"]
    )
    validation_checks["beats_persistence_f1_on_test"] = (
        test_metrics["f1_score"]
        > split_results["test"]["persistence"]["f1_score"]
    )
    f1_gap = training_metrics["f1_score"] - validation_metrics["f1_score"]
    auc_gap = (
        training_metrics["roc_auc"] - validation_metrics["roc_auc"]
        if training_metrics["roc_auc"] is not None
        and validation_metrics["roc_auc"] is not None
        else None
    )
    overfitting_detected = f1_gap > MAX_VALIDATION_F1_GAP or (
        auc_gap is not None and auc_gap > MAX_VALIDATION_AUC_GAP
    )

    all_rows = train_rows + validation_rows + test_rows
    positive_count = sum(row["label"] for row in rows)
    metadata = {
        "target": {
            "name": TARGET_NAME,
            "threshold_class": THRESHOLD_CLASS,
            "threshold_flux_w_m2": MINIMUM_FLARE_FLUX,
            "horizon_minutes": PREDICTION_HORIZON_MINUTES,
            "positive_definition": (
                "At least one transition from below to at or above the threshold "
                "occurs between adjacent valid samples from minute 0 through minute 60."
            ),
            "negative_definition": (
                "All 60 future one-minute samples are valid and no upward threshold "
                "crossing occurs."
            ),
            "label_source": "NOAA NCEI GOES XRS observed flux",
        },
        "source_summary": source_summary or {},
        "satellite": satellite,
        "feature_history_minutes": FEATURE_HISTORY_MINUTES,
        "feature_names": list(FEATURE_NAMES),
        "model_hyperparameters": MODEL_HYPERPARAMETERS,
        "decision_threshold": decision_threshold,
        "decision_threshold_selection": {
            "method": (
                "maximize validation F1 subject to validation false-positive "
                "rate and precision gates"
            ),
            "selected": selected_threshold is not None,
            "validation_only": True,
            "maximum_false_positive_rate": MAX_VALIDATION_FALSE_POSITIVE_RATE,
            "minimum_precision": MIN_VALIDATION_PRECISION,
        },
        "boundary_embargo_minutes": PREDICTION_HORIZON_MINUTES,
        "minimum_samples_per_class_per_split": MINIMUM_PER_CLASS_PER_SPLIT,
        "split_method": "chronological 60/20/20 with 60-minute label embargo",
        "split_counts": {
            name: result["class_distribution"]
            for name, result in split_results.items()
        },
        "splits": split_results,
        "validation_checks": validation_checks,
        "overfitting": {
            "detected": overfitting_detected,
            "training_minus_validation_f1": f1_gap,
            "training_minus_validation_roc_auc": auc_gap,
            "maximum_f1_gap": MAX_VALIDATION_F1_GAP,
            "maximum_roc_auc_gap": MAX_VALIDATION_AUC_GAP,
        },
        "labeled_sample_count": len(rows),
        "evaluated_split_sample_count": len(all_rows),
        "known_future_window_class_distribution": {
            "samples": len(rows),
            "positive": positive_count,
            "negative": len(rows) - positive_count,
        },
        "feature_history_candidate_count": feature_history_row_count,
        "unknown_incomplete_future_window_count": (
            feature_history_row_count - len(rows)
        ),
        "embargoed_labeled_window_count": len(rows) - len(all_rows),
        "first_labeled_observation": min(
            row["observed_at"] for row in all_rows
        ).isoformat(),
        "last_labeled_observation": max(
            row["observed_at"] for row in all_rows
        ).isoformat(),
        "probability_calibrated": False,
        "serving_calibration_compatibility": (
            "unverified: training uses NOAA NCEI science-quality GOES-13 data; "
            "the live NOAA SWPC feed is a different product/sensor era"
        ),
    }
    passed = all(validation_checks.values()) and not overfitting_detected
    result = {
        "status": "available" if passed else "not_validated",
        "validated": passed,
        "model": "RandomForestClassifier",
        "feature_names": list(FEATURE_NAMES),
        **metadata,
    }
    if not passed:
        result["reason"] = (
            "No model artifact was saved because validation/test gates, "
            "validation-only threshold selection, or the persistence comparison failed."
        )
        _atomic_json(metrics_path, result)
        return result

    artifact = {
        "artifact_version": ARTIFACT_VERSION,
        "target_name": TARGET_NAME,
        "threshold_class": THRESHOLD_CLASS,
        "threshold_flux_w_m2": MINIMUM_FLARE_FLUX,
        "horizon_minutes": PREDICTION_HORIZON_MINUTES,
        "feature_names": list(FEATURE_NAMES),
        "model_hyperparameters": MODEL_HYPERPARAMETERS,
        "decision_threshold": decision_threshold,
        "model": model,
        "validated": True,
        "training_satellite": satellite,
        "training_source": "NOAA NCEI GOES Science Quality",
        "serving_calibration_compatible": False,
        "probability_calibrated": False,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "training_metadata": metadata,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_model_path = model_path.with_suffix(model_path.suffix + ".tmp")
    joblib.dump(artifact, temporary_model_path)
    os.replace(temporary_model_path, model_path)
    _atomic_json(metrics_path, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Train an observed GOES X-ray C1.0 threshold target from local NOAA "
            "NCEI NetCDF data; this command does not access Supabase."
        )
    )
    parser.add_argument(
        "--path",
        type=Path,
        default=PROJECT_ROOT / "data" / "noaa_history",
        help="NCEI NetCDF archive directory.",
    )
    parser.add_argument(
        "--satellite",
        type=int,
        default=13,
        help="Train on one satellite only; streams are not cross-calibrated here.",
    )
    args = parser.parse_args()
    try:
        observations, source_summary = load_ncei_observations(
            args.path, satellite=args.satellite
        )
        result = train_observed_threshold_model(
            observations,
            satellite=args.satellite,
            source_summary=source_summary,
        )
    except (ObservedThresholdTrainingError, OSError, ValueError) as exc:
        result = {"status": "unavailable", "reason": str(exc)}
    print(json.dumps(result, indent=2))
    return 0 if result.get("status") == "available" else 1


if __name__ == "__main__":
    raise SystemExit(main())
