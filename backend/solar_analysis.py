"""Analysis helpers for GOES 0.1-0.8 nm X-ray flux observations."""

import math
from collections.abc import Iterable, Mapping
from typing import Any

_CLASS_THRESHOLDS = (
    (1e-4, "X"),
    (1e-5, "M"),
    (1e-6, "C"),
    (1e-7, "B"),
    (1e-8, "A"),
)
_ELEVATED_ACTIVITY_THRESHOLD = 1e-6


def _valid_flux(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        flux = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(flux) or flux < 0:
        return None
    return flux


def classify_xray_flux(flux: Any) -> dict[str, float | str | None]:
    """Return the GOES class and subclass multiplier for a valid flux."""
    numeric_flux = _valid_flux(flux)
    if numeric_flux is None:
        raise ValueError("X-ray flux must be a finite, non-negative number.")

    for threshold, class_name in _CLASS_THRESHOLDS:
        if numeric_flux >= threshold:
            subclass = numeric_flux / threshold
            return {
                "flux": numeric_flux,
                "class": class_name,
                "subclass": subclass,
                "classification": f"{class_name}{subclass:.1f}",
            }
    return {
        "flux": numeric_flux,
        "class": "Below A",
        "subclass": None,
        "classification": "Below A",
    }


def calculate_percentage_change(
    previous_reading: Any, current_reading: Any
) -> float | None:
    """Return percentage change, or None when either value or baseline is invalid."""
    previous = _valid_flux(previous_reading)
    current = _valid_flux(current_reading)
    if previous is None or current is None or previous == 0:
        return None
    return (current - previous) / previous * 100


def calculate_moving_averages(
    readings: Iterable[Any], window_size: int = 3
) -> list[float]:
    """Return trailing moving averages, using available readings at the start."""
    if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1:
        raise ValueError("window_size must be a positive integer.")

    valid_readings: list[float] = []
    for reading in readings:
        flux = _valid_flux(reading)
        if flux is None:
            raise ValueError("Readings must be finite, non-negative numbers.")
        valid_readings.append(flux)

    averages: list[float] = []
    for index in range(len(valid_readings)):
        start = max(0, index - window_size + 1)
        window = valid_readings[start : index + 1]
        averages.append(sum(window) / len(window))
    return averages


def identify_trend(
    readings: Iterable[Any], tolerance_percent: float = 5.0
) -> str:
    """Compare first and last readings and return increasing, decreasing, or stable."""
    values = list(readings)
    if len(values) < 2:
        raise ValueError("At least two readings are required to identify a trend.")

    first = _valid_flux(values[0])
    last = _valid_flux(values[-1])
    if first is None or last is None:
        raise ValueError("Readings must be finite, non-negative numbers.")
    if (
        isinstance(tolerance_percent, bool)
        or not isinstance(tolerance_percent, (int, float))
        or not math.isfinite(tolerance_percent)
        or tolerance_percent < 0
    ):
        raise ValueError("tolerance_percent must be a finite non-negative number.")

    if first == 0:
        if last == 0:
            return "stable"
        return "increasing"
    change = calculate_percentage_change(first, last)
    if change is None or abs(change) <= tolerance_percent:
        return "stable"
    return "increasing" if change > 0 else "decreasing"


def analyze_recent_observations(
    observations: Iterable[Mapping[str, Any]],
    moving_average_window: int = 3,
    confirmed_flare_event: bool = False,
) -> dict[str, Any]:
    """Summarize ordered observations without inferring a flare from class alone.

    ``confirmed_flare_event`` is reserved for confirmation from an authoritative
    event source. X-ray flux levels alone indicate activity, not a confirmed event.
    """
    if not isinstance(confirmed_flare_event, bool):
        raise ValueError("confirmed_flare_event must be a boolean.")

    valid_observations: list[tuple[Mapping[str, Any], float]] = []
    invalid_observation_count = 0
    for observation in observations:
        if not isinstance(observation, Mapping):
            invalid_observation_count += 1
            continue
        flux = _valid_flux(observation.get("flux"))
        if flux is None:
            invalid_observation_count += 1
            continue
        valid_observations.append((observation, flux))

    flux_readings = [flux for _, flux in valid_observations]
    moving_averages = calculate_moving_averages(
        flux_readings, window_size=moving_average_window
    )
    latest_observation = valid_observations[-1][0] if valid_observations else None
    latest_flux = flux_readings[-1] if flux_readings else None
    classification = (
        classify_xray_flux(latest_flux) if latest_flux is not None else None
    )

    return {
        "observation_count": len(valid_observations),
        "invalid_observation_count": invalid_observation_count,
        "latest_observation": latest_observation,
        "latest_classification": classification,
        "percentage_change": (
            calculate_percentage_change(flux_readings[-2], flux_readings[-1])
            if len(flux_readings) >= 2
            else None
        ),
        "moving_averages": moving_averages,
        "trend": (
            identify_trend(flux_readings) if len(flux_readings) >= 2 else "unknown"
        ),
        "elevated_xray_activity": (
            latest_flux is not None
            and latest_flux >= _ELEVATED_ACTIVITY_THRESHOLD
        ),
        "flare_event_status": (
            "confirmed"
            if confirmed_flare_event and latest_flux is not None
            else "unconfirmed"
        ),
    }
