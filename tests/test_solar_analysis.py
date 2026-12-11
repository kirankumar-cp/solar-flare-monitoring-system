import pytest

from backend.solar_analysis import (
    analyze_recent_observations,
    calculate_moving_averages,
    calculate_percentage_change,
    classify_xray_flux,
    identify_trend,
)


@pytest.mark.parametrize(
    ("flux", "flare_class", "subclass"),
    [
        (1e-8, "A", 1.0),
        (1e-7, "B", 1.0),
        (1e-6, "C", 1.0),
        (5e-6, "C", 5.0),
        (2e-5, "M", 2.0),
        (1e-4, "X", 1.0),
    ],
)
def test_classify_xray_flux(flux: float, flare_class: str, subclass: float) -> None:
    result = classify_xray_flux(flux)

    assert result["class"] == flare_class
    assert result["subclass"] == pytest.approx(subclass)
    assert result["classification"] == f"{flare_class}{subclass:.1f}"


@pytest.mark.parametrize("flux", [None, "bad", -1, float("nan"), float("inf"), True])
def test_classify_xray_flux_rejects_invalid_values(flux: object) -> None:
    with pytest.raises(ValueError):
        classify_xray_flux(flux)


@pytest.mark.parametrize(
    ("previous", "current", "expected"),
    [
        (2e-6, 3e-6, 50.0),
        (2e-6, 1e-6, -50.0),
        (2e-6, 2e-6, 0.0),
        (0.0, 1e-6, None),
        (None, 1e-6, None),
        (1e-6, float("nan"), None),
    ],
)
def test_calculate_percentage_change(
    previous: object, current: object, expected: float | None
) -> None:
    result = calculate_percentage_change(previous, current)

    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)


def test_calculate_moving_averages_uses_trailing_windows() -> None:
    assert calculate_moving_averages([1.0, 2.0, 6.0, 8.0], window_size=3) == [
        1.0,
        1.5,
        3.0,
        pytest.approx(16 / 3),
    ]


@pytest.mark.parametrize(
    ("readings", "expected"),
    [
        ([1e-6, 2e-6, 4e-6], "increasing"),
        ([4e-6, 2e-6, 1e-6], "decreasing"),
        ([1e-6, 1.02e-6], "stable"),
        ([0.0, 0.0], "stable"),
        ([0.0, 1e-8], "increasing"),
    ],
)
def test_identify_trend(readings: list[float], expected: str) -> None:
    assert identify_trend(readings) == expected


def test_identify_trend_requires_two_valid_readings() -> None:
    with pytest.raises(ValueError, match="At least two"):
        identify_trend([1e-6])
    with pytest.raises(ValueError, match="finite, non-negative"):
        identify_trend([1e-6, -1])


def test_analyze_recent_observations_separates_elevated_from_confirmed() -> None:
    observations = [
        {"time_tag": "2026-01-01T00:00:00Z", "flux": 1e-6},
        {"time_tag": "2026-01-01T00:01:00Z", "flux": 5e-6},
    ]

    result = analyze_recent_observations(observations)

    assert result["latest_classification"]["classification"] == "C5.0"
    assert result["elevated_xray_activity"] is True
    assert result["flare_event_status"] == "unconfirmed"
    assert result["trend"] == "increasing"


def test_analysis_confirms_only_when_explicitly_authorized() -> None:
    result = analyze_recent_observations(
        [{"flux": 1e-7}, {"flux": 1e-6}],
        confirmed_flare_event=True,
    )

    assert result["flare_event_status"] == "confirmed"


def test_analysis_skips_invalid_observations_without_classifying_them() -> None:
    result = analyze_recent_observations(
        [{"flux": None}, {"flux": float("nan")}, {"flux": 1e-8}]
    )

    assert result["invalid_observation_count"] == 2
    assert result["latest_classification"]["classification"] == "A1.0"
    assert result["elevated_xray_activity"] is False
    assert result["flare_event_status"] == "unconfirmed"


def test_analysis_with_no_valid_observations_has_no_classification() -> None:
    result = analyze_recent_observations([{"flux": None}, {"time_tag": "bad"}])

    assert result["latest_classification"] is None
    assert result["elevated_xray_activity"] is False
    assert result["flare_event_status"] == "unconfirmed"
    assert result["trend"] == "unknown"
