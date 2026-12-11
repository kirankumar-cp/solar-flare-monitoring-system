"""Leakage-safe features and labels for a one-hour GOES flare-risk target."""

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from statistics import median
from typing import Any

PREDICTION_HORIZON_MINUTES = 60
MODEL_ARTIFACT_VERSION = 2
FEATURE_HISTORY_MINUTES = 30
MAX_OBSERVATION_GAP_MINUTES = 5
MINIMUM_HISTORY_OBSERVATIONS = 7
MINIMUM_FLARE_CLASS = "C"
MINIMUM_FLARE_FLUX = 1e-6
OBSERVED_THRESHOLD_TARGET_NAME = "goes_xray_threshold_crossing_within_60m"
OBSERVED_THRESHOLD_CLASS = "C1.0"
FEATURE_NAMES = (
    "flux_w_m2",
    "log10_flux",
    "mean_log10_flux_5m",
    "mean_log10_flux_10m",
    "mean_log10_flux_30m",
    "max_log10_flux_30m",
    "std_log10_flux_10m",
    "std_log10_flux_30m",
    "log10_flux_rate_per_minute_5m",
    "log10_flux_rate_per_minute_10m",
    "log10_flux_trend_per_minute_30m",
    "elevated_flux_fraction_5m",
    "elevated_flux_fraction_10m",
    "elevated_flux_fraction_30m",
)
TRUSTED_EVENT_SOURCES = frozenset({"NOAA SWPC", "NASA DONKI"})
TRUSTED_OBSERVATION_SOURCES = frozenset(
    {"NOAA SWPC", "NOAA NCEI GOES Science Quality"}
)
_FLARE_CLASS_PATTERN = re.compile(r"^[ABCMX]\d+(?:\.\d+)?$", re.IGNORECASE)
_LOG_FLUX_FLOOR = 1e-12


class TrainingDataError(ValueError):
    """Raised when observations or event labels cannot support safe training."""


def parse_utc_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _valid_flux(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        flux = float(value)
    except (OverflowError, TypeError, ValueError):
        return None
    return flux if math.isfinite(flux) and flux >= 0 else None


def _ordered_observations(
    observations: Iterable[Mapping[str, Any]],
) -> list[tuple[datetime, float]]:
    ordered: list[tuple[datetime, float]] = []
    for observation in observations:
        if not isinstance(observation, Mapping):
            continue
        if observation.get("source") not in TRUSTED_OBSERVATION_SOURCES:
            continue
        if observation.get("energy") != "0.1-0.8nm":
            continue
        quality_flag = observation.get("quality_flag")
        if quality_flag is not None and (
            isinstance(quality_flag, bool) or quality_flag != 0
        ):
            continue
        timestamp = parse_utc_datetime(
            observation.get("observed_at") or observation.get("time_tag")
        )
        flux = _valid_flux(observation.get("flux"))
        if timestamp is not None and flux is not None:
            ordered.append((timestamp, flux))
    ordered.sort(key=lambda item: item[0])

    grouped: dict[datetime, list[float]] = {}
    for timestamp, flux in ordered:
        grouped.setdefault(timestamp, []).append(flux)
    return [(timestamp, median(fluxes)) for timestamp, fluxes in grouped.items()]


def _log_flux(flux: float) -> float:
    return math.log10(max(flux, _LOG_FLUX_FLOOR))


def _window_points(
    points: Sequence[tuple[datetime, float]], start: datetime, end: datetime
) -> list[tuple[datetime, float]]:
    preceding = [point for point in points if point[0] <= start]
    within = [point for point in points if start < point[0] <= end]
    return ([preceding[-1]] if preceding else []) + within


def _time_weighted_window(
    points: Sequence[tuple[datetime, float]],
    start: datetime,
    end: datetime,
) -> tuple[float, float, float]:
    weighted_sum = 0.0
    weighted_square_sum = 0.0
    weighted_elevated = 0.0
    duration = 0.0
    for current, following in zip(points, points[1:]):
        segment_start = max(start, current[0])
        segment_end = min(end, following[0])
        minutes = (segment_end - segment_start).total_seconds() / 60
        if minutes <= 0:
            continue
        value = _log_flux(current[1])
        weighted_sum += value * minutes
        weighted_square_sum += value * value * minutes
        if current[1] >= MINIMUM_FLARE_FLUX:
            weighted_elevated += minutes
        duration += minutes
    if duration <= 0:
        raise TrainingDataError("Insufficient observations to compute a time window.")
    mean = weighted_sum / duration
    variance = max(0.0, weighted_square_sum / duration - mean * mean)
    return mean, math.sqrt(variance), weighted_elevated / duration


def _complete_history(
    points: Sequence[tuple[datetime, float]], timestamp: datetime
) -> bool:
    start = timestamp - timedelta(minutes=FEATURE_HISTORY_MINUTES)
    window = _window_points(points, start, timestamp)
    if len(window) < MINIMUM_HISTORY_OBSERVATIONS or window[0][0] > start:
        return False
    max_gap = timedelta(minutes=MAX_OBSERVATION_GAP_MINUTES)
    if start - window[0][0] > max_gap:
        return False
    return all(
        following[0] - current[0] <= max_gap
        for current, following in zip(window, window[1:])
    )


def extract_feature_rows(
    observations: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Extract past-only features; omit rows without 30m of complete input data."""
    ordered = _ordered_observations(observations)
    rows: list[dict[str, Any]] = []
    history_start = 0
    for index, (timestamp, flux) in enumerate(ordered):
        cutoff = timestamp - timedelta(minutes=FEATURE_HISTORY_MINUTES)
        while (
            history_start < index
            and ordered[history_start][0] < cutoff
        ):
            history_start += 1
        points = ordered[max(0, history_start - 1) : index + 1]
        if not _complete_history(points, timestamp):
            continue

        current_log_flux = _log_flux(flux)
        window_features: dict[int, tuple[float, float, float]] = {}
        for minutes in (5, 10, FEATURE_HISTORY_MINUTES):
            start = timestamp - timedelta(minutes=minutes)
            window_features[minutes] = _time_weighted_window(
                _window_points(points, start, timestamp), start, timestamp
            )

        rate_window = _window_points(
            points, timestamp - timedelta(minutes=5), timestamp
        )
        rate_start, rate_flux = rate_window[0]
        rate_elapsed = (timestamp - rate_start).total_seconds() / 60
        if rate_elapsed <= 0:
            continue
        rate_window_10m = _window_points(
            points, timestamp - timedelta(minutes=10), timestamp
        )
        rate_start_10m, rate_flux_10m = rate_window_10m[0]
        rate_elapsed_10m = (timestamp - rate_start_10m).total_seconds() / 60
        if rate_elapsed_10m <= 0:
            continue
        trend_window = _window_points(
            points, timestamp - timedelta(minutes=FEATURE_HISTORY_MINUTES), timestamp
        )
        trend_start, trend_flux = trend_window[0]
        trend_elapsed = (timestamp - trend_start).total_seconds() / 60
        if trend_elapsed <= 0:
            continue

        max_log_flux = max(
            _log_flux(value)
            for observed_at, value in points
            if observed_at >= timestamp - timedelta(minutes=FEATURE_HISTORY_MINUTES)
        )
        rows.append(
            {
                "observed_at": timestamp,
                "features": {
                    "flux_w_m2": flux,
                    "log10_flux": current_log_flux,
                    "mean_log10_flux_5m": window_features[5][0],
                    "mean_log10_flux_10m": window_features[10][0],
                    "mean_log10_flux_30m": window_features[
                        FEATURE_HISTORY_MINUTES
                    ][0],
                    "max_log10_flux_30m": max_log_flux,
                    "std_log10_flux_10m": window_features[10][1],
                    "std_log10_flux_30m": window_features[
                        FEATURE_HISTORY_MINUTES
                    ][1],
                    "log10_flux_rate_per_minute_5m": (
                        current_log_flux - _log_flux(rate_flux)
                    )
                    / rate_elapsed,
                    "log10_flux_rate_per_minute_10m": (
                        current_log_flux - _log_flux(rate_flux_10m)
                    )
                    / rate_elapsed_10m,
                    "log10_flux_trend_per_minute_30m": (
                        current_log_flux - _log_flux(trend_flux)
                    )
                    / trend_elapsed,
                    "elevated_flux_fraction_5m": window_features[5][2],
                    "elevated_flux_fraction_10m": window_features[10][2],
                    "elevated_flux_fraction_30m": window_features[
                        FEATURE_HISTORY_MINUTES
                    ][2],
                },
            }
        )
    return rows


def _flare_event_onsets(events: Iterable[Mapping[str, Any]]) -> list[datetime]:
    onsets: list[datetime] = []
    for event in events:
        if not isinstance(event, Mapping):
            raise TrainingDataError("The trusted event catalog contains an invalid record.")
        if event.get("source") not in TRUSTED_EVENT_SOURCES:
            continue
        flare_class = event.get(
            "flare_class", event.get("class_type", event.get("classType"))
        )
        if not isinstance(flare_class, str) or not _FLARE_CLASS_PATTERN.fullmatch(
            flare_class.strip()
        ):
            raise TrainingDataError(
                "A trusted flare event has an invalid or incomplete GOES class."
            )
        if flare_class.strip()[0].upper() not in {"C", "M", "X"}:
            continue
        onset = parse_utc_datetime(
            event.get("start_time", event.get("beginTime"))
        )
        if onset is None:
            raise TrainingDataError(
                "A qualifying trusted flare event is missing its UTC onset time."
            )
        onsets.append(onset)
    return sorted(set(onsets))


def build_labeled_dataset(
    observations: Iterable[Mapping[str, Any]],
    events: Iterable[Mapping[str, Any]],
    *,
    coverage_start: datetime,
    coverage_end: datetime,
    horizon_minutes: int = PREDICTION_HORIZON_MINUTES,
    coverage_verified: bool = False,
    coverage_source: str | None = None,
    coverage_verification_note: str | None = None,
) -> list[dict[str, Any]]:
    """Label C-class-or-higher flare onsets in the next hour within verified coverage."""
    if coverage_verified is not True:
        raise TrainingDataError(
            "Verified complete event-catalog coverage is required before labeling."
        )
    if coverage_source not in TRUSTED_EVENT_SOURCES:
        raise TrainingDataError(
            "Coverage must be verified against NASA DONKI or NOAA SWPC."
        )
    if not isinstance(coverage_verification_note, str) or not coverage_verification_note.strip():
        raise TrainingDataError("A non-empty event-catalog verification note is required.")
    start = parse_utc_datetime(coverage_start)
    end = parse_utc_datetime(coverage_end)
    if start is None or end is None or start >= end:
        raise TrainingDataError("Valid coverage_start and coverage_end are required.")
    if (
        isinstance(horizon_minutes, bool)
        or not isinstance(horizon_minutes, int)
        or horizon_minutes < 1
    ):
        raise TrainingDataError("horizon_minutes must be a positive integer.")

    horizon = timedelta(minutes=horizon_minutes)
    event_onsets = _flare_event_onsets(events)
    rows: list[dict[str, Any]] = []
    for row in extract_feature_rows(observations):
        observed_at = row["observed_at"]
        label_end = observed_at + horizon
        if observed_at < start or label_end > end:
            continue
        label = int(any(observed_at < onset <= label_end for onset in event_onsets))
        rows.append({**row, "label": label})
    return rows


def build_observed_threshold_dataset(
    observations: Iterable[Mapping[str, Any]],
    *,
    threshold: float = MINIMUM_FLARE_FLUX,
    satellite: int | None = None,
    horizon_minutes: int = PREDICTION_HORIZON_MINUTES,
) -> list[dict[str, Any]]:
    """Label upward threshold crossings in a complete single-satellite future window."""
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or threshold <= 0
    ):
        raise TrainingDataError("threshold must be a positive finite flux.")
    if (
        isinstance(horizon_minutes, bool)
        or not isinstance(horizon_minutes, int)
        or horizon_minutes != PREDICTION_HORIZON_MINUTES
    ):
        raise TrainingDataError(
            f"horizon_minutes must be {PREDICTION_HORIZON_MINUTES}."
        )
    if satellite is not None and (
        isinstance(satellite, bool) or not isinstance(satellite, int) or satellite < 1
    ):
        raise TrainingDataError("satellite must be a positive GOES satellite number.")

    valid_observations: list[Mapping[str, Any]] = []
    identities: set[tuple[str, int | None]] = set()
    for observation in observations:
        if not isinstance(observation, Mapping):
            continue
        source = observation.get("source")
        if source not in TRUSTED_OBSERVATION_SOURCES:
            continue
        if observation.get("energy") != "0.1-0.8nm":
            continue
        quality_flag = observation.get("quality_flag")
        if quality_flag is not None and (
            isinstance(quality_flag, bool) or quality_flag != 0
        ):
            continue
        if source == "NOAA NCEI GOES Science Quality" and quality_flag != 0:
            continue
        timestamp = parse_utc_datetime(
            observation.get("observed_at") or observation.get("time_tag")
        )
        if timestamp is None or _valid_flux(observation.get("flux")) is None:
            continue

        satellite_value = observation.get("satellite")
        if satellite_value is None:
            satellite_number = None
        elif (
            isinstance(satellite_value, bool)
            or not isinstance(satellite_value, int)
            or satellite_value < 1
        ):
            raise TrainingDataError("Observation has an invalid GOES satellite number.")
        else:
            satellite_number = satellite_value
        if satellite is not None and satellite_number != satellite:
            continue
        identities.add((source, satellite_number))
        valid_observations.append(observation)

    if len(identities) > 1:
        raise TrainingDataError(
            "Observed-threshold training requires one source and one GOES satellite "
            "at a time; do not merge differently calibrated streams."
        )
    if not valid_observations:
        raise TrainingDataError(
            "No valid observations were found for the selected source and satellite."
        )

    source, satellite_number = next(iter(identities))
    ordered = _ordered_observations(valid_observations)
    flux_by_time = dict(ordered)
    feature_rows = extract_feature_rows(valid_observations)
    rows = []
    for row in feature_rows:
        observed_at = row["observed_at"]
        future_times = (
            observed_at + timedelta(minutes=offset)
            for offset in range(1, horizon_minutes + 1)
        )
        future_fluxes = [flux_by_time.get(future_time) for future_time in future_times]
        if any(value is None for value in future_fluxes):
            continue
        previous_flux = flux_by_time[observed_at]
        crossed = False
        for future_flux in future_fluxes:
            if previous_flux < threshold <= future_flux:
                crossed = True
                break
            previous_flux = future_flux
        rows.append(
            {
                **row,
                "label": int(crossed),
                "satellite": satellite_number,
                "source": source,
                "target_threshold_w_m2": float(threshold),
                "target_horizon_minutes": horizon_minutes,
            }
        )
    return rows


def feature_matrix(rows: Sequence[Mapping[str, Any]]) -> list[list[float]]:
    """Convert feature rows to ordered numeric model inputs."""
    matrix: list[list[float]] = []
    for row in rows:
        features = row.get("features")
        if not isinstance(features, Mapping):
            raise TrainingDataError("Feature row is missing its feature mapping.")
        values = [features.get(name) for name in FEATURE_NAMES]
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in values
        ):
            raise TrainingDataError("Feature row contains missing or invalid values.")
        matrix.append([float(value) for value in values])
    return matrix
