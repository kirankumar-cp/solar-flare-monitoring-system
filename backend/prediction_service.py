"""Serve a validated one-hour flare-risk class without probability claims."""

import json
import logging
import math
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
from backend.config import PROJECT_ROOT, settings
from backend.noaa_service import NOAAServiceError, noaa_service
from ml.evaluate_model import (
    MAX_TEST_FALSE_POSITIVE_RATE,
    MAX_VALIDATION_AUC_GAP,
    MAX_VALIDATION_F1_GAP,
    MAX_VALIDATION_FALSE_POSITIVE_RATE,
    MINIMUM_PER_CLASS_PER_SPLIT,
    MIN_TEST_PRECISION,
    MIN_VALIDATION_PRECISION,
    validation_gate_checks,
)
from ml.features import (
    FEATURE_NAMES,
    MODEL_ARTIFACT_VERSION,
    MINIMUM_FLARE_FLUX,
    OBSERVED_THRESHOLD_CLASS,
    OBSERVED_THRESHOLD_TARGET_NAME,
    PREDICTION_HORIZON_MINUTES,
    TRUSTED_OBSERVATION_SOURCES,
    extract_feature_rows,
    feature_matrix,
    parse_utc_datetime,
)

MODEL_PATH = PROJECT_ROOT / "models" / "flare_risk_model.joblib"
OBSERVED_THRESHOLD_MODEL_PATH = (
    PROJECT_ROOT / "models" / "goes_xray_threshold_model.joblib"
)
OBSERVED_THRESHOLD_METRICS_PATH = (
    PROJECT_ROOT / "models" / "goes_xray_threshold_metrics.json"
)
OBSERVED_THRESHOLD_ARTIFACT_VERSION = 2
logger = logging.getLogger(__name__)


def _unavailable(
    reason: str,
    *,
    latest_observation_time: datetime | None = None,
    observation_age_seconds: int | None = None,
    model_validation_status: str = "unavailable",
) -> dict[str, Any]:
    return {
        "status": "unavailable",
        "reason": reason,
        "prediction_horizon_minutes": PREDICTION_HORIZON_MINUTES,
        "prediction": None,
        "probability": None,
        "prediction_time": latest_observation_time,
        "latest_observation_time": latest_observation_time,
        "observation_age_seconds": observation_age_seconds,
        "model_validation_status": model_validation_status,
        "metrics": None,
    }


def _valid_split_metrics(metrics: Any) -> bool:
    if not isinstance(metrics, dict):
        return False
    integer_fields = ("sample_count", "positive_count", "negative_count")
    if any(
        isinstance(metrics.get(name), bool)
        or not isinstance(metrics.get(name), int)
        for name in integer_fields
    ):
        return False
    samples = metrics["sample_count"]
    positives = metrics["positive_count"]
    negatives = metrics["negative_count"]
    matrix = metrics.get("confusion_matrix")
    if (
        samples != positives + negatives
        or positives < MINIMUM_PER_CLASS_PER_SPLIT
        or negatives < MINIMUM_PER_CLASS_PER_SPLIT
        or not isinstance(matrix, list)
        or len(matrix) != 2
        or any(not isinstance(row, list) or len(row) != 2 for row in matrix)
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for row in matrix
            for value in row
        )
    ):
        return False

    true_negative, false_positive = matrix[0]
    false_negative, true_positive = matrix[1]
    if (
        true_negative + false_positive != negatives
        or false_negative + true_positive != positives
    ):
        return False
    denominator = true_positive + false_positive
    expected = {
        "precision": true_positive / denominator if denominator else 0.0,
        "recall": true_positive / positives,
        "f1_score": (
            2 * true_positive / (2 * true_positive + false_positive + false_negative)
            if true_positive
            else 0.0
        ),
        "false_positive_rate": false_positive / negatives,
        "false_negative_rate": false_negative / positives,
    }
    for name, value in expected.items():
        reported = metrics.get(name)
        if (
            isinstance(reported, bool)
            or not isinstance(reported, (int, float))
            or not math.isfinite(reported)
            or not math.isclose(reported, value, rel_tol=1e-9, abs_tol=1e-9)
        ):
            return False
    for name in ("roc_auc", "average_precision"):
        value = metrics.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            return False
    return True


def _valid_artifact(artifact: Any) -> bool:
    if not isinstance(artifact, dict):
        return False
    metadata = artifact.get("training_metadata")
    coverage = metadata.get("dataset_coverage") if isinstance(metadata, dict) else None
    evaluation = artifact.get("evaluation_metadata")
    checks = evaluation.get("validation_checks") if isinstance(evaluation, dict) else None
    validation_metrics = artifact.get("validation_metrics")
    test_metrics = artifact.get("test_metrics")
    try:
        if not (
            artifact.get("artifact_version") == MODEL_ARTIFACT_VERSION
            and artifact.get("validated") is True
            and artifact.get("validation_status") == "validated"
            and artifact.get("feature_names") == list(FEATURE_NAMES)
            and artifact.get("horizon_minutes") == PREDICTION_HORIZON_MINUTES
            and artifact.get("probability_calibrated") is False
            and hasattr(artifact.get("model"), "predict")
            and isinstance(metadata, dict)
            and isinstance(coverage, dict)
            and artifact.get("dataset_coverage") == coverage
            and coverage.get("event_coverage_verified") is True
            and coverage.get("verified_event_catalog_source")
            in {"NASA DONKI", "NOAA SWPC"}
            and metadata.get("coverage_source")
            == coverage.get("verified_event_catalog_source")
            and isinstance(coverage.get("event_coverage_verification_note"), str)
            and bool(coverage["event_coverage_verification_note"].strip())
            and isinstance(evaluation, dict)
            and isinstance(checks, dict)
            and not evaluation.get("overfitting_detected")
            and _valid_split_metrics(validation_metrics)
            and _valid_split_metrics(test_metrics)
        ):
            return False

        coverage_start = parse_utc_datetime(metadata.get("coverage_start"))
        coverage_end = parse_utc_datetime(metadata.get("coverage_end"))
        first_observation = parse_utc_datetime(
            coverage.get("first_labeled_observation")
        )
        last_observation = parse_utc_datetime(coverage.get("last_labeled_observation"))
        if (
            coverage_start is None
            or coverage_end is None
            or coverage_start >= coverage_end
            or first_observation is None
            or last_observation is None
            or not coverage_start <= first_observation <= last_observation <= coverage_end
            or metadata.get("labeled_sample_count")
            != metadata.get("train_samples")
            + metadata.get("validation_samples")
            + metadata.get("test_samples")
        ):
            return False

        split_counts = (
            (
                "train",
                metadata.get("train_samples"),
                metadata.get("train_positive_count"),
                metadata.get("train_negative_count"),
            ),
            (
                "validation",
                metadata.get("validation_samples"),
                metadata.get("validation_positive_count"),
                metadata.get("validation_negative_count"),
            ),
            (
                "test",
                metadata.get("test_samples"),
                metadata.get("test_positive_count"),
                metadata.get("test_negative_count"),
            ),
        )
        if any(
            any(isinstance(value, bool) or not isinstance(value, int) for value in values)
            or values[0] != values[1] + values[2]
            or values[1] < MINIMUM_PER_CLASS_PER_SPLIT
            or values[2] < MINIMUM_PER_CLASS_PER_SPLIT
            for _, *values in split_counts
        ):
            return False
        if (
            validation_metrics["sample_count"] != metadata["validation_samples"]
            or validation_metrics["positive_count"]
            != metadata["validation_positive_count"]
            or validation_metrics["negative_count"]
            != metadata["validation_negative_count"]
            or test_metrics["sample_count"] != metadata["test_samples"]
            or test_metrics["positive_count"] != metadata["test_positive_count"]
            or test_metrics["negative_count"] != metadata["test_negative_count"]
        ):
            return False

        expected_checks = validation_gate_checks(validation_metrics, test_metrics)
        if checks != expected_checks or not all(expected_checks.values()):
            return False
        expected_thresholds = {
            "maximum_validation_false_positive_rate": MAX_VALIDATION_FALSE_POSITIVE_RATE,
            "maximum_test_false_positive_rate": MAX_TEST_FALSE_POSITIVE_RATE,
            "minimum_validation_precision": MIN_VALIDATION_PRECISION,
            "minimum_test_precision": MIN_TEST_PRECISION,
            "minimum_test_f1_score": 0.0,
            "minimum_test_roc_auc_exclusive": 0.5,
            "test_average_precision_must_exceed_class_prevalence": True,
        }
        if evaluation.get("validation_thresholds") != expected_thresholds:
            return False
        gaps = evaluation.get("overfitting_metric_gaps")
        if (
            not isinstance(gaps, dict)
            or any(
                isinstance(gaps.get(name), bool)
                or not isinstance(gaps.get(name), (int, float))
                or not math.isfinite(gaps[name])
                for name in ("f1_score", "roc_auc")
            )
            or gaps["f1_score"] > MAX_VALIDATION_F1_GAP
            or gaps["roc_auc"] > MAX_VALIDATION_AUC_GAP
            or evaluation.get("overfitting_thresholds")
            != {
                "f1_score": MAX_VALIDATION_F1_GAP,
                "roc_auc": MAX_VALIDATION_AUC_GAP,
            }
        ):
            return False
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return False
    return True


def _latest_valid_observation_time(observations: list[dict[str, Any]]) -> datetime | None:
    timestamps = []
    for observation in observations:
        if (
            observation.get("source") not in TRUSTED_OBSERVATION_SOURCES
            or observation.get("energy") != "0.1-0.8nm"
            or observation.get("quality_flag") not in (None, 0)
        ):
            continue
        if isinstance(observation.get("flux"), bool):
            continue
        try:
            flux = float(observation.get("flux"))
        except (OverflowError, TypeError, ValueError):
            continue
        if not math.isfinite(flux) or flux < 0:
            continue
        timestamp = parse_utc_datetime(
            observation.get("observed_at", observation.get("time_tag"))
        )
        if timestamp is not None:
            timestamps.append(timestamp)
    return max(timestamps) if timestamps else None


def get_flare_prediction(
    *, model_path: Path = MODEL_PATH
) -> dict[str, Any]:
    """Return a categorical outlook only with a compatible validated model and data."""
    artifact: Any = None
    artifact_reason: str | None = None
    if not model_path.is_file():
        artifact_reason = "No validated model artifact is available."
    else:
        try:
            artifact = joblib.load(model_path)
        except (
            OSError,
            EOFError,
            ValueError,
            TypeError,
            ImportError,
            AttributeError,
            pickle.UnpicklingError,
        ) as exc:
            artifact_reason = f"The model artifact could not be loaded: {type(exc).__name__}."
        else:
            if not _valid_artifact(artifact):
                artifact = None
                artifact_reason = (
                    "The model artifact is not validated for the current feature and "
                    "evaluation requirements."
                )

    try:
        observations = noaa_service.fetch_recent_observations()
    except NOAAServiceError as exc:
        reason = artifact_reason or f"Recent NOAA observations are unavailable: {exc}"
        return _unavailable(reason)

    latest_observation_time = _latest_valid_observation_time(observations)
    if latest_observation_time is None:
        return _unavailable(
            artifact_reason or "No valid NOAA observations are available for prediction."
        )

    now = datetime.now(timezone.utc)
    age = (now - latest_observation_time).total_seconds()
    age_seconds = max(0, int(age))
    if age < 0:
        return _unavailable(
            "The latest NOAA observation is future-dated.",
            latest_observation_time=latest_observation_time,
            observation_age_seconds=age_seconds,
        )
    if age > settings.noaa_max_observation_age_seconds:
        return _unavailable(
            "The latest NOAA observation is stale.",
            latest_observation_time=latest_observation_time,
            observation_age_seconds=age_seconds,
        )

    rows = extract_feature_rows(observations)
    if not rows or rows[-1]["observed_at"] != latest_observation_time:
        return _unavailable(
            "Insufficient recent NOAA observations for the 30-minute feature history.",
            latest_observation_time=latest_observation_time,
            observation_age_seconds=age_seconds,
        )
    if artifact is None:
        return _unavailable(
            artifact_reason or "No validated model artifact is available.",
            latest_observation_time=latest_observation_time,
            observation_age_seconds=age_seconds,
        )

    try:
        prediction = int(artifact["model"].predict(feature_matrix([rows[-1]]))[0])
    except (AttributeError, IndexError, TypeError, ValueError, RuntimeError) as exc:
        return _unavailable(
            f"The validated model could not produce an output: {type(exc).__name__}.",
            latest_observation_time=latest_observation_time,
            observation_age_seconds=age_seconds,
            model_validation_status="validated",
        )
    if prediction not in (0, 1):
        return _unavailable(
            "The model returned an unsupported prediction class.",
            latest_observation_time=latest_observation_time,
            observation_age_seconds=age_seconds,
            model_validation_status="validated",
        )

    return {
        "status": "available",
        "reason": None,
        "prediction_horizon_minutes": PREDICTION_HORIZON_MINUTES,
        "prediction": (
            "elevated_flare_risk" if prediction == 1 else "no_elevated_risk"
        ),
        "probability": None,
        "prediction_time": latest_observation_time,
        "latest_observation_time": latest_observation_time,
        "observation_age_seconds": age_seconds,
        "model_validation_status": "validated",
        "metrics": {
            "validation": artifact["validation_metrics"],
            "test": artifact["test_metrics"],
        },
        "interpretation": (
            "Categorical model output for C-class-or-higher flare onset within "
            "60 minutes; not a calibrated probability."
        ),
    }


def _observed_threshold_unavailable(
    reason: str,
    *,
    model_validation_status: str = "unavailable",
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "status": "unavailable",
        "reason": reason,
        "prediction_horizon_minutes": PREDICTION_HORIZON_MINUTES,
        "prediction": None,
        "probability": None,
        "prediction_time": None,
        "latest_observation_time": None,
        "observation_age_seconds": None,
        "model_validation_status": model_validation_status,
        "metrics": metrics,
        "prediction_target": OBSERVED_THRESHOLD_TARGET_NAME,
        "threshold_class": OBSERVED_THRESHOLD_CLASS,
        "threshold_flux_w_m2": MINIMUM_FLARE_FLUX,
        "label_source": "NOAA NCEI GOES XRS observed flux",
        "interpretation": (
            "Target: whether observed 0.1-0.8 nm GOES X-ray flux crosses upward "
            "from below C1.0 to C1.0 or higher within the next 60 minutes."
        ),
    }


def _valid_observed_threshold_artifact(artifact: Any) -> bool:
    if not isinstance(artifact, dict):
        return False
    validation_metrics = artifact.get("validation_metrics")
    test_metrics = artifact.get("test_metrics")
    training_metadata = artifact.get("training_metadata")
    if not isinstance(training_metadata, dict):
        return False
    target = training_metadata.get("target")
    splits = training_metadata.get("splits")
    if not isinstance(target, dict) or not isinstance(splits, dict):
        return False
    validation = splits.get("validation")
    test = splits.get("test")
    if not isinstance(validation, dict) or not isinstance(test, dict):
        return False
    validation_model = validation.get("random_forest")
    test_model = test.get("random_forest")
    validation_baseline = validation.get("persistence")
    test_baseline = test.get("persistence")
    overfitting = training_metadata.get("overfitting")
    checks = training_metadata.get("validation_checks")
    threshold_selection = training_metadata.get("decision_threshold_selection")
    decision_threshold = artifact.get("decision_threshold")
    try:
        if not (
            artifact.get("artifact_version") == OBSERVED_THRESHOLD_ARTIFACT_VERSION
            and artifact.get("target_name") == OBSERVED_THRESHOLD_TARGET_NAME
            and artifact.get("threshold_class") == OBSERVED_THRESHOLD_CLASS
            and artifact.get("threshold_flux_w_m2") == MINIMUM_FLARE_FLUX
            and artifact.get("horizon_minutes") == PREDICTION_HORIZON_MINUTES
            and artifact.get("feature_names") == list(FEATURE_NAMES)
            and artifact.get("model_hyperparameters")
            == training_metadata.get("model_hyperparameters")
            and isinstance(decision_threshold, (int, float))
            and not isinstance(decision_threshold, bool)
            and math.isfinite(decision_threshold)
            and training_metadata.get("decision_threshold") == decision_threshold
            and isinstance(threshold_selection, dict)
            and threshold_selection.get("selected") is True
            and threshold_selection.get("validation_only") is True
            and artifact.get("validated") is True
            and artifact.get("probability_calibrated") is False
            and artifact.get("training_source") == "NOAA NCEI GOES Science Quality"
            and isinstance(artifact.get("training_satellite"), int)
            and not isinstance(artifact.get("training_satellite"), bool)
            and hasattr(artifact.get("model"), "predict")
            and artifact.get("serving_calibration_compatible") is False
            and target.get("name") == OBSERVED_THRESHOLD_TARGET_NAME
            and target.get("threshold_flux_w_m2") == MINIMUM_FLARE_FLUX
            and target.get("horizon_minutes") == PREDICTION_HORIZON_MINUTES
            and training_metadata.get("satellite")
            == artifact.get("training_satellite")
            and training_metadata.get("probability_calibrated") is False
            and validation_model == validation_metrics
            and test_model == test_metrics
            and _valid_split_metrics(validation_metrics)
            and _valid_split_metrics(test_metrics)
            and _valid_split_metrics(validation_baseline)
            and _valid_split_metrics(test_baseline)
            and isinstance(overfitting, dict)
            and overfitting.get("detected") is False
            and isinstance(checks, dict)
        ):
            return False
        expected_checks = validation_gate_checks(validation_metrics, test_metrics)
        expected_checks["beats_persistence_f1_on_validation"] = (
            validation_metrics["f1_score"]
            > validation_baseline["f1_score"]
        )
        expected_checks["beats_persistence_f1_on_test"] = (
            test_metrics["f1_score"] > test_baseline["f1_score"]
        )
        expected_checks["decision_threshold_selected_on_validation"] = (
            threshold_selection.get("selected") is True
        )
        if any(
            split.get("random_forest", {}).get("precision_recall", {}).get(
                "decision_threshold"
            )
            != decision_threshold
            for split in (validation, test)
        ):
            return False
        return checks == expected_checks and all(expected_checks.values())
    except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError):
        return False


def _observed_threshold_report() -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if not OBSERVED_THRESHOLD_METRICS_PATH.is_file():
        return None, None
    try:
        report = json.loads(
            OBSERVED_THRESHOLD_METRICS_PATH.read_text(encoding="utf-8")
        )
    except (OSError, TypeError, ValueError) as exc:
        logger.warning(
            "The observed-threshold evaluation report could not be read (%s).",
            type(exc).__name__,
        )
        return None, None
    if not isinstance(report, dict):
        logger.warning("The observed-threshold evaluation report is malformed.")
        return None, None
    target = report.get("target")
    splits = report.get("splits")
    if not (
        report.get("status") in {"available", "not_validated"}
        and report.get("feature_names") == list(FEATURE_NAMES)
        and isinstance(target, dict)
        and target.get("name") == OBSERVED_THRESHOLD_TARGET_NAME
        and target.get("threshold_flux_w_m2") == MINIMUM_FLARE_FLUX
        and target.get("horizon_minutes") == PREDICTION_HORIZON_MINUTES
        and isinstance(splits, dict)
    ):
        logger.warning("The observed-threshold evaluation report is incompatible.")
        return None, None

    metrics: dict[str, Any] = {}
    for split_name in ("validation", "test"):
        split = splits.get(split_name)
        if not isinstance(split, dict):
            return None, None
        model_metrics = split.get("random_forest")
        persistence_metrics = split.get("persistence")
        if not _valid_split_metrics(model_metrics) or not _valid_split_metrics(
            persistence_metrics
        ):
            logger.warning(
                "The observed-threshold evaluation report has invalid %s metrics.",
                split_name,
            )
            return None, None
        metrics[split_name] = model_metrics
        metrics.setdefault("persistence", {})[split_name] = persistence_metrics
    return report, metrics


def get_observed_threshold_prediction(
    *, model_path: Path = OBSERVED_THRESHOLD_MODEL_PATH
) -> dict[str, Any]:
    """Report only a compatible observed-flux model; never imply flare-event labels."""
    if not model_path.is_file():
        report, report_metrics = _observed_threshold_report()
        report_reason = report.get("reason") if isinstance(report, dict) else None
        return _observed_threshold_unavailable(
            report_reason
            or "No held-out-validated GOES X-ray threshold model artifact is available.",
            metrics=report_metrics,
        )
    try:
        artifact = joblib.load(model_path)
    except (
        OSError,
        EOFError,
        ValueError,
        TypeError,
        ImportError,
        AttributeError,
        pickle.UnpicklingError,
    ) as exc:
        return _observed_threshold_unavailable(
            f"The threshold model artifact could not be loaded: {type(exc).__name__}."
        )
    if not _valid_observed_threshold_artifact(artifact):
        return _observed_threshold_unavailable(
            "The model artifact is not validated for the observed GOES threshold target."
        )

    metrics = {
        "validation": artifact["validation_metrics"],
        "test": artifact["test_metrics"],
        "persistence": {
            "validation": artifact["training_metadata"]["splits"]["validation"][
                "persistence"
            ],
            "test": artifact["training_metadata"]["splits"]["test"]["persistence"],
        },
    }
    if artifact.get("serving_calibration_compatible") is not True:
        return _observed_threshold_unavailable(
            "The offline model passed chronological validation, but NOAA NCEI "
            "science-quality GOES-13 training data has not been cross-calibrated "
            "to the live NOAA SWPC feed. No live prediction was issued.",
            model_validation_status="validated",
            metrics=metrics,
        )

    return _observed_threshold_unavailable(
        "Live inference is disabled until training and live observation calibration "
        "compatibility is independently verified.",
        model_validation_status="validated",
        metrics=metrics,
    )
