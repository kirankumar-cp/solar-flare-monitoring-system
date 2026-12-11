import json
from datetime import datetime, timedelta, timezone
from dataclasses import replace
from unittest.mock import MagicMock

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier

from backend import main
from backend.database import DatabaseError
from backend.noaa_service import NOAAServiceError
from backend import prediction_service
from backend.prediction_service import get_flare_prediction
from backend.nasa_service import NASAServiceError
from backend.config import settings
from ml.evaluate_model import calculate_metrics, validation_gate_checks
from ml.features import FEATURE_NAMES


def _recent_history() -> list[dict[str, object]]:
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    return [
        {
            "observed_at": now - timedelta(minutes=offset),
            "time_tag": (now - timedelta(minutes=offset)).isoformat(),
            "flux": 1e-7,
            "energy": "0.1-0.8nm",
            "source": "NOAA SWPC",
        }
        for offset in range(30, -1, -1)
    ]


def _write_valid_artifact(path) -> None:
    model = DummyClassifier(strategy="constant", constant=0)
    model.fit([[0.0] * len(FEATURE_NAMES), [1.0] * len(FEATURE_NAMES)], [0, 1])
    metrics = {
        "sample_count": 100,
        "positive_count": 40,
        "negative_count": 60,
        "precision": 32 / 35,
        "recall": 0.8,
        "f1_score": 64 / 75,
        "confusion_matrix": [[57, 3], [8, 32]],
        "false_positive_rate": 0.05,
        "false_negative_rate": 0.2,
        "roc_auc": 0.8,
        "average_precision": 0.75,
    }
    coverage = {
        "first_labeled_observation": "2015-01-13T20:24:00+00:00",
        "last_labeled_observation": "2015-06-30T23:59:00+00:00",
        "event_coverage_verified": True,
        "verified_event_catalog_source": "NASA DONKI",
        "event_coverage_verification_note": "Verified test fixture.",
    }
    validation_thresholds = {
        "maximum_validation_false_positive_rate": 0.1,
        "maximum_test_false_positive_rate": 0.1,
        "minimum_validation_precision": 0.5,
        "minimum_test_precision": 0.5,
        "minimum_test_f1_score": 0.0,
        "minimum_test_roc_auc_exclusive": 0.5,
        "test_average_precision_must_exceed_class_prevalence": True,
    }
    joblib.dump(
        {
            "artifact_version": 2,
            "model": model,
            "validated": True,
            "validation_status": "validated",
            "feature_names": list(FEATURE_NAMES),
            "horizon_minutes": 60,
            "probability_calibrated": False,
            "training_metadata": {
                "coverage_start": "2015-01-13T00:00:00+00:00",
                "coverage_end": "2015-07-06T00:00:00+00:00",
                "coverage_source": "NASA DONKI",
                "labeled_sample_count": 500,
                "train_samples": 300,
                "train_positive_count": 120,
                "train_negative_count": 180,
                "validation_samples": 100,
                "validation_positive_count": 40,
                "validation_negative_count": 60,
                "test_samples": 100,
                "test_positive_count": 40,
                "test_negative_count": 60,
                "dataset_coverage": coverage,
            },
            "dataset_coverage": coverage,
            "evaluation_metadata": {
                "validation_checks": validation_gate_checks(metrics, metrics),
                "validation_thresholds": validation_thresholds,
                "overfitting_detected": False,
                "overfitting_metric_gaps": {"f1_score": 0.0, "roc_auc": 0.0},
                "overfitting_thresholds": {"f1_score": 0.25, "roc_auc": 0.15},
            },
            "validation_metrics": metrics,
            "test_metrics": metrics,
        },
        path,
    )


@pytest.fixture
def client() -> TestClient:
    return TestClient(main.app)


def _observation(
    time_tag: str | None = None, flux: float = 2e-6
) -> dict[str, object]:
    time_tag = time_tag or datetime.now(timezone.utc).isoformat()
    return {
        "time_tag": time_tag,
        "satellite": 18,
        "flux": flux,
        "observed_flux": flux,
        "energy": "0.1-0.8nm",
    }


def test_root_and_health_return_structured_data(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        main,
        "get_connection_status",
        lambda: {"connected": True, "database": "solar_flare_db"},
    )

    assert client.get("/").json()["documentation"] == "/docs"
    assert client.get("/health").json() == {
        "status": "healthy",
        "database_connected": True,
    }


def test_current_fetches_classifies_and_persists_without_secrets(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main.noaa_service, "fetch_latest_observation", _observation)
    saved: list[dict[str, object]] = []
    monkeypatch.setattr(main, "save_observation", lambda value: saved.append(value) or True)

    response = client.get("/api/solar/current")

    assert response.status_code == 200
    result = response.json()
    assert result["classification"]["classification"] == "C2.0"
    assert result["elevated_xray_activity"] is True
    assert result["stored"] is True
    assert len(saved) == 1
    assert "nasa_api_key" not in response.text.lower()


def test_current_returns_service_unavailable_when_noaa_fails(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail() -> None:
        raise NOAAServiceError("NOAA unavailable")

    monkeypatch.setattr(main.noaa_service, "fetch_latest_observation", fail)

    response = client.get("/api/solar/current")

    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "noaa_unavailable"


def test_current_never_reports_stored_if_database_fails(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main.noaa_service, "fetch_latest_observation", _observation)

    def fail_save(_: dict[str, object]) -> bool:
        raise DatabaseError("database down")

    monkeypatch.setattr(main, "save_observation", fail_save)

    response = client.get("/api/solar/current")

    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "database_write_failed"
    assert '"stored":true' not in response.text


def test_current_reports_unstored_when_database_is_not_configured(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main.noaa_service, "fetch_latest_observation", _observation)

    def database_not_configured(_: dict[str, object]) -> bool:
        raise DatabaseError("SUPABASE_DB_URL is not configured.")

    monkeypatch.setattr(main, "save_observation", database_not_configured)

    response = client.get("/api/solar/current")

    assert response.status_code == 200
    assert response.json()["stored"] is False


def test_history_returns_observations_from_database(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        main,
        "get_observations",
        lambda start, end, limit: [
            {
                **_observation(),
                "observed_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
                "source": "NOAA SWPC",
            }
        ],
    )

    response = client.get("/api/solar/history?limit=20")

    assert response.status_code == 200
    assert response.json()["count"] == 1
    assert response.json()["observations"][0]["flux"] == 2e-6


def test_status_returns_analysis_and_trend(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        main,
        "get_observations",
        lambda limit: [
            {**_observation("2026-01-01T00:00:00Z", 1e-6), "observed_at": datetime(2026, 1, 1, tzinfo=timezone.utc)},
            {**_observation("2026-01-01T00:01:00Z", 2e-6), "observed_at": datetime(2026, 1, 1, 0, 1, tzinfo=timezone.utc)},
        ],
    )

    response = client.get("/api/solar/status")

    assert response.status_code == 200
    assert response.json()["trend"] == "increasing"
    assert response.json()["latest_classification"]["classification"] == "C2.0"


def test_probabilities_returns_noaa_forecast(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        main.noaa_service,
        "fetch_probability_forecast",
        lambda: [{"date": "2026-01-01", "c_class": 25}],
    )

    response = client.get("/api/solar/probabilities")

    assert response.status_code == 200
    assert response.json()["count"] == 1
    assert response.json()["forecasts"][0]["c_class"] == 25


def test_events_uses_supabase_repository(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        main,
        "get_events",
        lambda limit: [
        {
            "id": "event-id",
            "event_id": "2026-01-01",
            "start_time": datetime(2026, 1, 1, tzinfo=timezone.utc),
            "flare_class": "C1.0",
            "private_value": "not returned",
        }
        ],
    )

    response = client.get("/api/solar/events")

    assert response.status_code == 200
    event = response.json()["events"][0]
    assert event["id"] == "event-id"
    assert event["flare_class"] == "C1.0"
    assert "private_value" not in event


def test_database_status_does_not_expose_connection_error_details(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        main,
        "get_connection_status",
        lambda: {
            "connected": False,
            "database": "solar_flare_db",
            "error": "mongodb://sensitive-secret",
        },
    )

    response = client.get("/api/database/status")

    assert response.status_code == 200
    assert response.json() == {"connected": False, "database": "solar_flare_db"}
    assert "sensitive-secret" not in response.text


def test_refresh_endpoint_saves_latest_observation(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main.noaa_service, "fetch_latest_observation", _observation)
    monkeypatch.setattr(main, "save_observation", lambda _: True)

    response = client.post("/api/solar/refresh")

    assert response.status_code == 200
    assert response.json()["refreshed"] is True
    assert response.json()["stored"] is True


def test_cors_allows_configured_frontend_origins(client: TestClient) -> None:
    for origin in (
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "https://solar-flare-monitoring-system-1.onrender.com",
    ):
        response = client.options(
            "/api/solar/current",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "GET",
            },
        )
        assert response.headers["access-control-allow-origin"] == origin


def test_openapi_lists_requested_endpoints(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]

    assert {
        "/",
        "/health",
        "/api/solar/current",
        "/api/solar/history",
        "/api/solar/status",
        "/api/solar/probabilities",
        "/api/solar/events",
        "/api/database/status",
        "/api/solar/refresh",
        "/api/ml/prediction",
    } <= set(paths)


def test_ml_prediction_reports_unavailable_without_validated_model(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        main,
        "get_observed_threshold_prediction",
        lambda: {
            "status": "unavailable",
            "reason": "No validated model artifact is available.",
            "prediction_horizon_minutes": 60,
            "prediction_target": "goes_xray_threshold_crossing_within_60m",
            "threshold_class": "C1.0",
            "threshold_flux_w_m2": 1e-6,
            "label_source": "NOAA NCEI GOES XRS observed flux",
            "prediction": None,
            "probability": None,
        },
    )

    response = client.get("/api/ml/prediction")

    assert response.status_code == 200
    assert response.json()["status"] == "unavailable"
    assert response.json()["prediction"] is None
    assert response.json()["probability"] is None
    assert response.json()["prediction_target"] == (
        "goes_xray_threshold_crossing_within_60m"
    )
    assert response.json()["threshold_class"] == "C1.0"


def test_ml_prediction_route_returns_validation_and_observation_metadata(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    observed_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
    monkeypatch.setattr(
        main,
        "get_observed_threshold_prediction",
        lambda: {
            "status": "available",
            "reason": None,
            "prediction_horizon_minutes": 60,
            "prediction_target": "goes_xray_threshold_crossing_within_60m",
            "threshold_class": "C1.0",
            "threshold_flux_w_m2": 1e-6,
            "label_source": "NOAA NCEI GOES XRS observed flux",
            "prediction": "threshold_crossed",
            "probability": None,
            "prediction_time": observed_at,
            "latest_observation_time": observed_at,
            "observation_age_seconds": 30,
            "model_validation_status": "validated",
            "interpretation": "Categorical outlook.",
            "metrics": {
                "validation": {"false_positive_rate": 0.05},
                "test": {"false_negative_rate": 0.1},
            },
        },
    )

    response = client.get("/api/ml/prediction")

    assert response.status_code == 200
    result = response.json()
    assert result["model_validation_status"] == "validated"
    assert result["latest_observation_time"] == "2026-01-01T00:00:00Z"
    assert result["metrics"]["test"]["false_negative_rate"] == 0.1
    assert result["probability"] is None
    assert result["prediction_target"] == "goes_xray_threshold_crossing_within_60m"
    assert result["threshold_class"] == "C1.0"


def test_observed_threshold_prediction_withholds_unverified_live_calibration(
    tmp_path, monkeypatch
) -> None:
    model_path = tmp_path / "threshold.joblib"
    model_path.touch()
    artifact = {
        "validation_metrics": {"f1_score": 0.8},
        "test_metrics": {"f1_score": 0.8},
        "training_metadata": {
            "splits": {
                "validation": {"persistence": {"f1_score": 0.2}},
                "test": {"persistence": {"f1_score": 0.2}},
            }
        },
        "serving_calibration_compatible": False,
    }
    monkeypatch.setattr(prediction_service.joblib, "load", lambda path: artifact)
    monkeypatch.setattr(
        prediction_service,
        "_valid_observed_threshold_artifact",
        lambda candidate: candidate is artifact,
    )
    monkeypatch.setattr(
        prediction_service.noaa_service,
        "fetch_recent_observations",
        lambda: pytest.fail("unverified calibration must block live inference"),
    )

    result = prediction_service.get_observed_threshold_prediction(
        model_path=model_path
    )

    assert result["status"] == "unavailable"
    assert result["prediction"] is None
    assert result["model_validation_status"] == "validated"
    assert result["prediction_target"] == "goes_xray_threshold_crossing_within_60m"
    assert "cross-calibrated" in result["reason"]
    assert result["metrics"]["test"]["f1_score"] == 0.8


def test_unavailable_threshold_api_includes_valid_offline_evaluation(tmp_path, monkeypatch) -> None:
    labels = [0] * 60 + [1] * 40
    predicted = [0] * 57 + [1] * 3 + [0] * 8 + [1] * 32
    scores = [0.1] * 57 + [0.9] * 3 + [0.2] * 8 + [0.8] * 32
    model_metrics = calculate_metrics(
        labels, predicted, scores, decision_threshold=0.5
    )
    persistence_metrics = calculate_metrics(
        labels, [0] * len(labels), [0.0] * len(labels), decision_threshold=1e-6
    )
    report_path = tmp_path / "metrics.json"
    report_path.write_text(
        json.dumps(
            {
                "status": "not_validated",
                "reason": "The held-out model did not pass all gates.",
                "feature_names": list(FEATURE_NAMES),
                "target": {
                    "name": "goes_xray_threshold_crossing_within_60m",
                    "threshold_flux_w_m2": 1e-6,
                    "horizon_minutes": 60,
                },
                "splits": {
                    split: {
                        "random_forest": model_metrics,
                        "persistence": persistence_metrics,
                    }
                    for split in ("validation", "test")
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        prediction_service, "OBSERVED_THRESHOLD_METRICS_PATH", report_path
    )

    result = prediction_service.get_observed_threshold_prediction(
        model_path=tmp_path / "missing.joblib"
    )

    assert result["status"] == "unavailable"
    assert result["prediction"] is None
    assert result["reason"] == "The held-out model did not pass all gates."
    assert result["metrics"]["validation"]["f1_score"] == model_metrics["f1_score"]
    assert (
        result["metrics"]["persistence"]["test"]["f1_score"]
        == persistence_metrics["f1_score"]
    )


def test_nasa_status_exposes_configuration_not_secret(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        main.nasa_service,
        "get_status",
        lambda: {
            "configured": True,
            "status": "access_denied",
            "last_checked_at": None,
            "message": "NASA DONKI denied access.",
        },
    )

    response = client.get("/api/nasa/status")

    assert response.status_code == 200
    assert response.json()["status"] == "access_denied"
    assert "api_key" not in response.text.lower()


def test_nasa_events_unavailable_does_not_break_noaa_monitoring(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail():
        raise NASAServiceError("rate_limited", "NASA DONKI rate limit reached.")

    monkeypatch.setattr(main.nasa_service, "fetch_flare_events", fail)
    monkeypatch.setattr(
        main.nasa_service,
        "get_status",
        lambda: {
            "configured": True,
            "status": "rate_limited",
            "last_checked_at": None,
            "message": "Try again later.",
        },
    )
    monkeypatch.setattr(main.noaa_service, "fetch_latest_observation", _observation)
    monkeypatch.setattr(main, "save_observation", lambda _: True)

    response = client.get("/api/nasa/events")
    current_response = client.get("/api/solar/current")

    assert response.status_code == 200
    assert response.json()["status"] == "rate_limited"
    assert response.json()["events"] == []
    assert current_response.status_code == 200


def test_stale_noaa_reading_is_explicitly_flagged(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    old_time = datetime(2020, 1, 1, tzinfo=timezone.utc).isoformat()
    monkeypatch.setattr(
        main.noaa_service,
        "fetch_latest_observation",
        lambda: _observation(old_time),
    )
    monkeypatch.setattr(main, "save_observation", lambda _: True)
    monkeypatch.setattr(
        main,
        "settings",
        replace(settings, noaa_max_observation_age_seconds=60),
    )

    response = client.get("/api/solar/current")

    assert response.status_code == 200
    assert response.json()["stale"] is True
    assert response.json()["observation_age_seconds"] > 60


def test_nasa_events_are_persisted_by_official_event_data(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    event = {
        "event_id": "NASA-1",
        "source": "NASA DONKI",
        "start_time": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "flare_class": "C1.0",
    }
    saved: list[dict[str, object]] = []
    monkeypatch.setattr(main.nasa_service, "fetch_flare_events", lambda: [event])
    monkeypatch.setattr(main, "save_event", lambda item: saved.append(item) or True)

    response = client.get("/api/nasa/events")

    assert response.status_code == 200
    assert response.json()["count"] == 1
    assert response.json()["events"][0]["event_id"] == "NASA-1"
    assert saved == [event]


def test_missing_ml_artifact_is_reported_unavailable(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        prediction_service.noaa_service,
        "fetch_recent_observations",
        MagicMock(return_value=[]),
    )
    result = get_flare_prediction(model_path=tmp_path / "missing.joblib")

    assert result["status"] == "unavailable"
    assert result["prediction"] is None
    assert result["probability"] is None
    assert result["prediction_horizon_minutes"] == 60


def test_live_solar_activity_returns_partial_real_feeds(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime.now(timezone.utc).replace(microsecond=0)
    xray = {
        "time_tag": now.isoformat().replace("+00:00", "Z"),
        "satellite": 18,
        "flux": 5.2e-7,
        "observed_flux": 5.3e-7,
        "energy": "0.1-0.8nm",
        "source": "NOAA SWPC",
    }
    wind = {
        "time_tag": now.isoformat().replace("+00:00", "Z"),
        "source": "SOLAR1",
        "active": True,
        "speed_km_s": 369.8,
        "density_cm3": 1.75,
    }
    mag = {
        "time_tag": now.isoformat().replace("+00:00", "Z"),
        "source": "SOLAR1",
        "active": True,
        "bt_nT": 5.12,
        "bz_gsm_nT": 1.26,
        "bz_gse_nT": 0.72,
    }
    monkeypatch.setattr(main.noaa_service, "fetch_recent_observations", lambda: [xray])
    monkeypatch.setattr(main.noaa_service, "fetch_recent_solar_wind", lambda: [wind])
    monkeypatch.setattr(main.noaa_service, "fetch_recent_magnetic_field", lambda: [mag])

    response = client.get("/api/solar/live")

    assert response.status_code == 200
    result = response.json()
    assert result["xray"]["observation"]["satellite"] == 18
    assert result["solar_wind"]["speed_km_s"] == 369.8
    assert result["solar_wind"]["density_cm3"] == 1.75
    assert result["magnetic_field"]["bt_nT"] == 5.12
    assert result["magnetic_field"]["bz_gsm_nT"] == 1.26
    assert "refresh_interval_seconds" in result


def test_live_solar_activity_handles_feed_outages(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(_: object = None) -> None:
        raise NOAAServiceError("NOAA feed unavailable")

    monkeypatch.setattr(main.noaa_service, "fetch_recent_observations", unavailable)
    monkeypatch.setattr(main.noaa_service, "fetch_recent_solar_wind", unavailable)
    monkeypatch.setattr(main.noaa_service, "fetch_recent_magnetic_field", unavailable)

    response = client.get("/api/solar/live")

    assert response.status_code == 200
    result = response.json()
    assert result["xray"]["status"] == "unavailable"
    assert result["solar_wind"]["status"] == "unavailable"
    assert result["magnetic_field"]["status"] == "unavailable"


def test_earth_image_endpoint_returns_epic_metadata(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        main.nasa_service,
        "fetch_latest_epic_image",
        lambda: {
            "image_url": "https://epic.gsfc.nasa.gov/archive/natural/2026/12/08/png/test.png",
            "captured_at": "2026-12-08T00:31:45Z",
            "caption": "NASA DSCOVR EPIC Earth observation",
            "source": "NASA DSCOVR EPIC",
        },
    )

    response = client.get("/api/earth/image")

    assert response.status_code == 200
    assert response.json()["source"] == "NASA DSCOVR EPIC"
    assert response.json()["captured_at"] == "2026-12-08T00:31:45Z"


def test_nasa_cme_events_are_reported_separately(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    event = {
        "event_id": "2026-01-01T12:00:00-CME-001",
        "start_time": datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
        "speed_km_s": 850.0,
        "half_width": 35.0,
        "latitude": 12.0,
        "longitude": -20.0,
        "source": "NASA DONKI",
        "source_url": "https://ccmc.gsfc.nasa.gov/DONKI/",
        "event_type": "CME",
    }
    monkeypatch.setattr(main.nasa_service, "fetch_cme_events", lambda: [event])

    response = client.get("/api/nasa/cme-events")

    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "available"
    assert result["count"] == 1
    assert result["events"][0]["event_type"] == "CME"
    assert result["events"][0]["speed_km_s"] == 850.0


def test_prediction_loads_only_compatible_validated_artifact(tmp_path, monkeypatch) -> None:
    model_path = tmp_path / "validated.joblib"
    _write_valid_artifact(model_path)
    monkeypatch.setattr(
        prediction_service.noaa_service,
        "fetch_recent_observations",
        MagicMock(return_value=_recent_history()),
    )

    result = get_flare_prediction(model_path=model_path)

    assert result["status"] == "available"
    assert result["prediction"] == "no_elevated_risk"
    assert result["probability"] is None
    assert result["model_validation_status"] == "validated"
    assert result["latest_observation_time"] is not None
    assert result["metrics"]["test"]["false_positive_rate"] == 0.05


def test_prediction_rejects_stale_latest_observation(tmp_path, monkeypatch) -> None:
    model_path = tmp_path / "validated.joblib"
    _write_valid_artifact(model_path)
    now = datetime.now(timezone.utc) - timedelta(minutes=20)
    history = [
        {
            "observed_at": now - timedelta(minutes=30 - offset),
            "time_tag": (now - timedelta(minutes=30 - offset)).isoformat(),
            "flux": 1e-7,
            "energy": "0.1-0.8nm",
            "source": "NOAA SWPC",
        }
        for offset in range(31)
    ]
    monkeypatch.setattr(
        prediction_service.noaa_service,
        "fetch_recent_observations",
        MagicMock(return_value=history),
    )

    result = get_flare_prediction(model_path=model_path)

    assert result["status"] == "unavailable"
    assert result["prediction"] is None
    assert result["reason"] == "The latest NOAA observation is stale."
    assert result["latest_observation_time"] == now


def test_prediction_requires_complete_recent_feature_history(tmp_path, monkeypatch) -> None:
    model_path = tmp_path / "validated.joblib"
    _write_valid_artifact(model_path)
    history = _recent_history()[-5:]
    monkeypatch.setattr(
        prediction_service.noaa_service,
        "fetch_recent_observations",
        MagicMock(return_value=history),
    )

    result = get_flare_prediction(model_path=model_path)

    assert result["status"] == "unavailable"
    assert result["prediction"] is None
    assert "Insufficient recent NOAA observations" in result["reason"]


def test_prediction_rejects_invalid_or_future_observations(tmp_path, monkeypatch) -> None:
    model_path = tmp_path / "validated.joblib"
    _write_valid_artifact(model_path)
    history = _recent_history()
    history[-1] = {**history[-1], "flux": float("nan")}
    monkeypatch.setattr(
        prediction_service.noaa_service,
        "fetch_recent_observations",
        MagicMock(return_value=history),
    )

    invalid_result = get_flare_prediction(model_path=model_path)
    future = datetime.now(timezone.utc) + timedelta(minutes=1)
    future_history = _recent_history()
    future_history[-1] = {
        **future_history[-1],
        "observed_at": future,
        "time_tag": future.isoformat(),
    }
    monkeypatch.setattr(
        prediction_service.noaa_service,
        "fetch_recent_observations",
        MagicMock(return_value=future_history),
    )
    future_result = get_flare_prediction(model_path=model_path)

    assert invalid_result["status"] == "unavailable"
    assert invalid_result["prediction"] is None
    assert future_result["status"] == "unavailable"
    assert future_result["reason"] == "The latest NOAA observation is future-dated."


def test_prediction_rejects_legacy_or_unvalidated_artifact(tmp_path, monkeypatch) -> None:
    model_path = tmp_path / "legacy.joblib"
    joblib.dump({"model": object(), "validated": True}, model_path)
    monkeypatch.setattr(
        prediction_service.noaa_service,
        "fetch_recent_observations",
        MagicMock(return_value=_recent_history()),
    )

    result = get_flare_prediction(model_path=model_path)

    assert result["status"] == "unavailable"
    assert result["prediction"] is None
    assert "not validated" in result["reason"]


def test_prediction_recomputes_validation_gates_instead_of_trusting_flags(
    tmp_path, monkeypatch
) -> None:
    model_path = tmp_path / "forged-validation.joblib"
    _write_valid_artifact(model_path)
    artifact = joblib.load(model_path)
    artifact["test_metrics"]["roc_auc"] = 0.4
    joblib.dump(artifact, model_path)
    monkeypatch.setattr(
        prediction_service.noaa_service,
        "fetch_recent_observations",
        MagicMock(return_value=_recent_history()),
    )

    result = get_flare_prediction(model_path=model_path)

    assert result["status"] == "unavailable"
    assert result["prediction"] is None
    assert "not validated" in result["reason"]


def test_prediction_uses_live_noaa_observations_not_database_history(
    tmp_path, monkeypatch
) -> None:
    model_path = tmp_path / "validated.joblib"
    _write_valid_artifact(model_path)
    observations = _recent_history()
    fetch = MagicMock(return_value=observations)
    monkeypatch.setattr(
        prediction_service.noaa_service, "fetch_recent_observations", fetch
    )

    result = get_flare_prediction(model_path=model_path)

    assert result["status"] == "available"
    assert result["latest_observation_time"] is not None
    fetch.assert_called_once_with()
