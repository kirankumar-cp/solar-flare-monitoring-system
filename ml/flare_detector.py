"""Feature extraction and a deterministic baseline for GOES X-ray flux."""

import math
from collections.abc import Iterable, Mapping
from typing import Any

from ml.features import extract_feature_rows

FLARE_ALERT_THRESHOLD = 1e-6
_CLASS_THRESHOLDS = (
    (1e-4, "X"),
    (1e-5, "M"),
    (1e-6, "C"),
    (1e-7, "B"),
    (1e-8, "A"),
)


def extract_features(
    observations: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Expose the exact past-only feature rows used by training and inference."""
    return [
        {
            "time_tag": row["observed_at"].isoformat().replace("+00:00", "Z"),
            **row["features"],
        }
        for row in extract_feature_rows(observations)
    ]


def classify_flux(flux: float) -> dict[str, float | str | bool]:
    """Classify flux using standard GOES thresholds without a probability claim."""
    if isinstance(flux, bool):
        raise ValueError("Flux must be numeric.")
    try:
        numeric_flux = float(flux)
    except (TypeError, ValueError) as exc:
        raise ValueError("Flux must be numeric.") from exc
    if not math.isfinite(numeric_flux) or numeric_flux < 0:
        raise ValueError("Flux must be finite and non-negative.")

    flare_class = "Below A"
    for threshold, class_name in _CLASS_THRESHOLDS:
        if numeric_flux >= threshold:
            flare_class = f"{class_name}{numeric_flux / threshold:.1f}"
            break

    return {
        "flux": numeric_flux,
        "flare_class": flare_class,
        "alert": numeric_flux >= FLARE_ALERT_THRESHOLD,
        "alert_threshold": FLARE_ALERT_THRESHOLD,
    }


def detect_flare(
    observations: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Assess the newest trusted NOAA observation after building shared features."""
    records = list(observations)
    if not records:
        raise ValueError("At least one observation is required.")

    features = extract_features(records)
    if not features:
        raise ValueError(
            "Insufficient valid NOAA observations for the 30-minute feature history."
        )

    latest = features[-1]
    assessment = classify_flux(latest["flux_w_m2"])
    return {
        **assessment,
        "time_tag": latest["time_tag"],
        "features": latest,
    }
