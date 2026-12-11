import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from ml import train_model as train_model_module
from ml import train_observed_threshold as observed_threshold_module
from ml.evaluate_model import (
    EvaluationDataError,
    calculate_metrics,
    chronological_split,
    select_decision_threshold,
)
from ml.features import (
    FEATURE_NAMES,
    PREDICTION_HORIZON_MINUTES,
    TrainingDataError,
    build_observed_threshold_dataset,
    build_labeled_dataset,
    extract_feature_rows,
    feature_matrix,
    parse_utc_datetime,
)
from ml.train_model import train_from_records


START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _observation(minutes: int, flux: float = 1e-7) -> dict[str, object]:
    time = START + timedelta(minutes=minutes)
    return {
        "observed_at": time,
        "time_tag": time.isoformat(),
        "flux": flux,
        "energy": "0.1-0.8nm",
        "source": "NOAA SWPC",
    }


def _observations(end_minute: int, *, start_minute: int = 0) -> list[dict[str, object]]:
    return [_observation(minute) for minute in range(start_minute, end_minute + 1)]


def test_feature_rows_use_only_authentic_noaa_records_and_past_values() -> None:
    observations = _observations(32)
    observations[31] = {**observations[31], "source": "synthetic"}
    observations[32] = _observation(32, 3e-7)
    rows = extract_feature_rows(observations)

    assert len(rows) == 2
    assert rows[-1]["features"]["flux_w_m2"] == pytest.approx(3e-7)
    assert list(rows[-1]["features"]) == list(FEATURE_NAMES)
    future_changed = extract_feature_rows(observations + [_observation(33, 1e-3)])
    assert future_changed[-2] == rows[-1]


def test_added_historical_features_measure_only_past_xray_activity() -> None:
    observations = [
        _observation(minute, 1e-6 if minute >= 25 else 1e-7)
        for minute in range(31)
    ]

    row = extract_feature_rows(observations)[-1]
    features = row["features"]

    assert features["std_log10_flux_30m"] > 0
    assert features["log10_flux_rate_per_minute_10m"] == pytest.approx(0.1)
    assert features["elevated_flux_fraction_10m"] == pytest.approx(0.5)
    assert features["elevated_flux_fraction_30m"] == pytest.approx(1 / 6)
    future_changed = extract_feature_rows(
        observations + [_observation(31, 1e-3), _observation(32, 1e-3)]
    )
    assert future_changed[-3] == row


def test_duplicate_time_observations_are_aggregated_across_satellites() -> None:
    rows = extract_feature_rows(
        _observations(30)
        + [{**_observation(30, 3e-7), "satellite": 19}]
    )

    assert len(rows) == 1
    assert rows[0]["features"]["log10_flux"] == pytest.approx(
        math.log10(2e-7)
    )


def test_dataset_labels_only_future_authoritative_flare_events() -> None:
    observations = _observations(200)
    events = [
        {
            "source": "NASA DONKI",
            "flare_class": "C1.2",
            "start_time": START + timedelta(minutes=60),
            "peak_time": START + timedelta(minutes=80),
        },
        {
            "source": "unknown",
            "flare_class": "X1.0",
            "start_time": START + timedelta(minutes=90),
            "peak_time": START + timedelta(minutes=90),
        },
        {
            "source": "NOAA SWPC",
            "flare_class": "B2.0",
            "start_time": START + timedelta(minutes=150),
        },
    ]

    rows = build_labeled_dataset(
        observations,
        events,
        coverage_start=START + timedelta(minutes=30),
        coverage_end=START + timedelta(minutes=260),
        coverage_verified=True,
        coverage_source="NASA DONKI",
        coverage_verification_note="Verified test catalog interval.",
    )

    labels = {row["observed_at"]: row["label"] for row in rows}
    assert labels[START + timedelta(minutes=30)] == 1
    assert labels[START + timedelta(minutes=70)] == 0
    assert labels[START + timedelta(minutes=100)] == 0
    assert all(
        row["observed_at"] + timedelta(minutes=PREDICTION_HORIZON_MINUTES)
        <= START + timedelta(minutes=260)
        for row in rows
    )


def test_dataset_does_not_make_negative_labels_outside_coverage() -> None:
    rows = build_labeled_dataset(
        _observations(90),
        [],
        coverage_start=START,
        coverage_end=START + timedelta(minutes=90),
        coverage_verified=True,
        coverage_source="NASA DONKI",
        coverage_verification_note="Verified test catalog interval.",
    )

    assert [row["observed_at"] for row in rows] == [START + timedelta(minutes=30)]


def test_feature_matrix_has_stable_column_order() -> None:
    row = extract_feature_rows(_observations(30))[0]

    assert len(feature_matrix([row])[0]) == len(FEATURE_NAMES)


def test_chronological_split_preserves_time_order_and_requires_both_classes() -> None:
    rows = [
        {
            "observed_at": START + timedelta(minutes=index * 120),
            "label": index % 2,
        }
        for index in range(50)
    ]

    train, validation, test = chronological_split(rows, minimum_per_class=2)

    assert train[-1]["observed_at"] < validation[0]["observed_at"]
    assert validation[-1]["observed_at"] < test[0]["observed_at"]
    assert (
        train[-1]["observed_at"] + timedelta(minutes=PREDICTION_HORIZON_MINUTES)
        <= validation[0]["observed_at"]
    )
    assert (
        validation[-1]["observed_at"] + timedelta(minutes=PREDICTION_HORIZON_MINUTES)
        <= test[0]["observed_at"]
    )
    with pytest.raises(EvaluationDataError, match="positive and negative"):
        chronological_split(rows[:12], minimum_per_class=2)


def test_evaluation_records_expected_metrics() -> None:
    result = calculate_metrics(
        [0, 1, 0, 1],
        [0, 1, 1, 1],
        [0.1, 0.9, 0.7, 0.8],
    )

    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == 1
    assert result["f1_score"] == pytest.approx(0.8)
    assert result["confusion_matrix"] == [[1, 1], [0, 2]]
    assert result["false_positive_rate"] == pytest.approx(0.5)
    assert result["false_negative_rate"] == 0
    assert result["roc_auc"] == 1
    assert result["average_precision"] == 1
    assert "not a calibrated probability" in result["roc_auc_interpretation"]


def test_decision_threshold_selection_uses_only_validation_gates() -> None:
    threshold = select_decision_threshold(
        [0, 0, 0, 0, 1, 1, 1, 1],
        [0.1, 0.2, 0.3, 0.9, 0.5, 0.6, 0.7, 0.8],
        max_false_positive_rate=0.25,
        min_precision=0.5,
    )

    assert threshold == pytest.approx(0.5)
    assert select_decision_threshold(
        [0, 0, 1, 1],
        [0.9, 0.8, 0.2, 0.1],
        max_false_positive_rate=0.1,
        min_precision=0.5,
    ) is None


def test_training_stays_unavailable_without_real_labeled_data(tmp_path) -> None:
    result = train_from_records(
        [_observation(0)],
        [],
        coverage_start=START,
        coverage_end=START + timedelta(days=1),
        coverage_verified=True,
        coverage_source="NASA DONKI",
        coverage_verification_note="Verified test catalog interval.",
        model_path=tmp_path / "model.joblib",
        metrics_path=tmp_path / "metrics.json",
    )

    assert result["status"] == "unavailable"
    assert "Not enough labeled examples" in result["reason"]
    assert not (tmp_path / "model.joblib").exists()
    assert not (tmp_path / "metrics.json").exists()


def test_dataset_refuses_labels_without_explicit_event_coverage() -> None:
    with pytest.raises(TrainingDataError, match="coverage is required"):
        build_labeled_dataset(
            _observations(30),
            [],
            coverage_start=START,
            coverage_end=START + timedelta(hours=2),
        )


def test_feature_history_rejects_large_gaps_but_recovers_after_gap() -> None:
    observations = [
        _observation(minute)
        for minute in range(61)
        if not 10 <= minute <= 20
    ]

    rows = extract_feature_rows(observations)
    timestamps = {row["observed_at"] for row in rows}

    assert START + timedelta(minutes=40) not in timestamps
    assert START + timedelta(minutes=52) in timestamps


def test_feature_pipeline_uses_utc_and_rejects_invalid_flux_values() -> None:
    observations = [
        _observation(minute)
        for minute in range(31)
    ]
    observations.extend(
        [
            {**_observation(31), "flux": float("nan")},
            {**_observation(31), "observed_at": "invalid-time"},
        ]
    )

    rows = extract_feature_rows(observations)

    assert rows[-1]["observed_at"] == START + timedelta(minutes=30)
    assert rows[-1]["observed_at"].tzinfo == timezone.utc
    assert parse_utc_datetime("2026-01-01T01:00:00+01:00") == datetime(
        2026, 1, 1, tzinfo=timezone.utc
    )
    assert parse_utc_datetime("2026-01-01T00:00:00") == datetime(
        2026, 1, 1, tzinfo=timezone.utc
    )


def test_feature_pipeline_rejects_boolean_quality_flags() -> None:
    observations = _observations(30)
    observations[-1]["quality_flag"] = False

    assert extract_feature_rows(observations) == []


def test_qualifying_event_requires_onset_and_class_threshold() -> None:
    observations = _observations(120)
    with pytest.raises(TrainingDataError, match="missing its UTC onset"):
        build_labeled_dataset(
            observations,
            [{"source": "NASA DONKI", "flare_class": "C1.0", "peak_time": START}],
            coverage_start=START,
            coverage_end=START + timedelta(minutes=120),
            coverage_verified=True,
            coverage_source="NASA DONKI",
            coverage_verification_note="Verified test catalog interval.",
        )


def test_qualifying_event_requires_explicit_catalog_source_and_note() -> None:
    with pytest.raises(TrainingDataError, match="NASA DONKI or NOAA SWPC"):
        build_labeled_dataset(
            _observations(90),
            [],
            coverage_start=START,
            coverage_end=START + timedelta(minutes=90),
            coverage_verified=True,
        )


def _ncei_observations(
    end_minute: int,
    *,
    missing: set[int] | None = None,
    flagged: set[int] | None = None,
    satellite: int = 13,
) -> list[dict[str, object]]:
    missing = missing or set()
    flagged = flagged or set()
    return [
        {
            **_observation(minute),
            "source": "NOAA NCEI GOES Science Quality",
            "satellite": satellite,
            "quality_flag": 1 if minute in flagged else 0,
        }
        for minute in range(end_minute + 1)
        if minute not in missing
    ]


def test_observed_threshold_labels_use_future_flux_only_and_require_complete_hour() -> None:
    observations = _ncei_observations(200)
    observations[90] = {**observations[90], "flux": 1e-6}

    rows = build_observed_threshold_dataset(observations, satellite=13)
    by_time = {row["observed_at"]: row for row in rows}

    assert by_time[START + timedelta(minutes=30)]["label"] == 1
    assert by_time[START + timedelta(minutes=91)]["label"] == 0
    assert (
        by_time[START + timedelta(minutes=30)]["features"]
        == extract_feature_rows(observations)[0]["features"]
    )

    missing_future = build_observed_threshold_dataset(
        _ncei_observations(200, missing={90}), satellite=13
    )
    assert START + timedelta(minutes=30) not in {
        row["observed_at"] for row in missing_future
    }


def test_observed_threshold_rejects_flagged_future_and_mixed_satellites() -> None:
    flagged_future = build_observed_threshold_dataset(
        _ncei_observations(200, flagged={90}), satellite=13
    )
    assert START + timedelta(minutes=30) not in {
        row["observed_at"] for row in flagged_future
    }

    with pytest.raises(TrainingDataError, match="one source and one GOES satellite"):
        build_observed_threshold_dataset(
            _ncei_observations(100)
            + _ncei_observations(100, satellite=15),
            satellite=None,
        )


def test_observed_threshold_requires_an_upward_crossing_from_below() -> None:
    already_elevated = _ncei_observations(150)
    already_elevated = [
        {**row, "flux": 1e-6} for row in already_elevated
    ]
    persistent_rows = build_observed_threshold_dataset(
        already_elevated, satellite=13
    )
    assert persistent_rows[0]["label"] == 0

    falls_then_rises = [
        {
            **row,
            "flux": 1e-6 if minute < 40 or minute >= 90 else 1e-7,
        }
        for minute, row in enumerate(_ncei_observations(150))
    ]
    falls_then_rises[90] = {**falls_then_rises[90], "flux": 1e-6}
    crossing_rows = build_observed_threshold_dataset(
        falls_then_rises, satellite=13
    )
    row_at_30 = next(row for row in crossing_rows if row["observed_at"] == START + timedelta(minutes=30))
    assert row_at_30["label"] == 1


def test_observed_threshold_model_is_not_saved_without_persistence_f1_gain(
    tmp_path, monkeypatch
) -> None:
    class PersistenceClassifier:
        def __init__(self, **kwargs) -> None:
            pass

        def fit(self, features, labels):
            return self

        def predict(self, features):
            return np.array([int(row[0] >= 1e-6) for row in features])

        def predict_proba(self, features):
            positive = self.predict(features)
            return np.column_stack((1 - positive, positive))

    observations = []
    for minute in range(12_000):
        flux = 1.1e-6 if minute % 240 < 30 else 1e-7
        observations.append(
            {
                **_observation(minute, flux),
                "source": "NOAA NCEI GOES Science Quality",
                "satellite": 13,
                "quality_flag": 0,
            }
        )
    monkeypatch.setattr(
        observed_threshold_module,
        "RandomForestClassifier",
        PersistenceClassifier,
    )
    monkeypatch.setattr(
        observed_threshold_module,
        "validation_gate_checks",
        lambda validation, test: {"other_gates": True},
    )
    monkeypatch.setattr(observed_threshold_module, "MAX_VALIDATION_F1_GAP", 100)
    monkeypatch.setattr(observed_threshold_module, "MAX_VALIDATION_AUC_GAP", 100)

    model_path = tmp_path / "model.joblib"
    metrics_path = tmp_path / "metrics.json"
    result = observed_threshold_module.train_observed_threshold_model(
        observations,
        satellite=13,
        model_path=model_path,
        metrics_path=metrics_path,
    )

    assert result["status"] == "not_validated"
    assert result["validation_checks"]["beats_persistence_f1_on_validation"] is False
    assert result["validation_checks"]["beats_persistence_f1_on_test"] is False
    assert result["unknown_incomplete_future_window_count"] == (
        result["feature_history_candidate_count"]
        - result["labeled_sample_count"]
    )
    assert not model_path.exists()
    assert metrics_path.exists()


def test_training_rejects_high_false_alarm_model_and_does_not_save_artifact(
    tmp_path, monkeypatch
) -> None:
    class AlwaysPositiveClassifier:
        def __init__(self, **kwargs) -> None:
            self.parameters = kwargs

        def fit(self, features, labels):
            self.training_shape = (len(features), len(labels))
            return self

        def predict(self, features):
            return np.ones(len(features), dtype=int)

        def predict_proba(self, features):
            return np.tile([0.1, 0.9], (len(features), 1))

    monkeypatch.setattr(
        train_model_module, "RandomForestClassifier", AlwaysPositiveClassifier
    )
    coverage_end = START + timedelta(minutes=2460)
    observations = _observations(2400)
    events = [
        {
            "source": "NASA DONKI",
            "flare_class": "C1.0",
            "start_time": START + timedelta(minutes=minute),
        }
        for minute in range(60, 2461, 120)
    ]

    result = train_model_module.train_from_records(
        observations,
        events,
        coverage_start=START,
        coverage_end=coverage_end,
        coverage_verified=True,
        coverage_source="NASA DONKI",
        coverage_verification_note="Verified synthetic fixture interval.",
        model_path=tmp_path / "model.joblib",
        metrics_path=tmp_path / "metrics.json",
    )

    assert result["status"] == "not_validated"
    assert result["validation"]["false_positive_rate"] > 0.10
    assert result["overfitting"]["validation_checks"]["test_false_positive_rate"] is False
    assert not (tmp_path / "model.joblib").exists()
    assert not (tmp_path / "metrics.json").exists()
