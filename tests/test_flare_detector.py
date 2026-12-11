from datetime import datetime, timedelta, timezone

import pytest

from ml.flare_detector import classify_flux, detect_flare, extract_features
from ml.features import FEATURE_NAMES, extract_feature_rows


START = datetime(2025, 1, 1, tzinfo=timezone.utc)


def _observations(end_minute: int, flux: float = 1e-7) -> list[dict[str, object]]:
    return [
        {
            "time_tag": (START + timedelta(minutes=minute)).isoformat(),
            "observed_at": START + timedelta(minutes=minute),
            "flux": flux,
            "energy": "0.1-0.8nm",
            "source": "NOAA SWPC",
        }
        for minute in range(end_minute + 1)
    ]


@pytest.mark.parametrize(
    ("flux", "flare_class", "alert"),
    [
        (0.0, "Below A", False),
        (1e-8, "A1.0", False),
        (1e-7, "B1.0", False),
        (1e-6, "C1.0", True),
        (1e-5, "M1.0", True),
        (1e-4, "X1.0", True),
    ],
)
def test_classify_flux_uses_goes_thresholds(
    flux: float, flare_class: str, alert: bool
) -> None:
    result = classify_flux(flux)

    assert result["flare_class"] == flare_class
    assert result["alert"] is alert


@pytest.mark.parametrize("flux", [-1.0, float("nan"), float("inf")])
def test_classify_flux_rejects_invalid_values(flux: float) -> None:
    with pytest.raises(ValueError):
        classify_flux(flux)

def test_classify_flux_rejects_booleans() -> None:
    with pytest.raises(ValueError, match="numeric"):
        classify_flux(True)


def test_detector_features_match_training_pipeline() -> None:
    observations = _observations(30)
    detector_rows = extract_features(observations)
    training_rows = extract_feature_rows(observations)

    assert len(detector_rows) == len(training_rows) == 1
    assert set(detector_rows[0]) == {"time_tag", *FEATURE_NAMES}
    assert {
        name: detector_rows[0][name] for name in FEATURE_NAMES
    } == training_rows[0]["features"]


def test_extract_features_ignores_invalid_flux_and_untrusted_sources() -> None:
    observations = _observations(31)
    observations[30]["flux"] = -1
    observations[31]["source"] = "synthetic"

    assert extract_features(observations) == []


def test_detect_flare_assesses_newest_observation_with_shared_features() -> None:
    result = detect_flare(_observations(30, flux=2e-6))

    assert result["time_tag"] == "2025-01-01T00:30:00Z"
    assert result["flare_class"] == "C2.0"
    assert result["alert"] is True
    assert set(result["features"]) == {"time_tag", *FEATURE_NAMES}


def test_detect_flare_rejects_empty_observations() -> None:
    with pytest.raises(ValueError, match="At least one observation"):
        detect_flare([])


def test_detect_flare_requires_complete_feature_history() -> None:
    with pytest.raises(ValueError, match="30-minute feature history"):
        detect_flare(_observations(10))
