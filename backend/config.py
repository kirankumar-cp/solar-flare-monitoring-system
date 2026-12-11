"""Load application settings from the project .env file and environment."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

NASA_KEY_PLACEHOLDER = "PASTE_YOUR_NASA_API_KEY_HERE"


def _positive_integer(name: str, default: int) -> int:
    value = os.getenv(name, str(default))
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return parsed


def _optional_nasa_key() -> str | None:
    value = os.getenv("NASA_API_KEY", "").strip()
    if not value or value == NASA_KEY_PLACEHOLDER:
        return None
    return value


@dataclass(frozen=True)
class Settings:
    """Backend-only configuration; never serialize this object to API clients."""

    nasa_api_key: str | None
    nasa_donki_base_url: str
    noaa_xray_live_url: str
    noaa_xray_history_url: str
    noaa_probability_url: str
    noaa_rtsw_wind_url: str
    noaa_rtsw_mag_url: str
    supabase_db_url: str | None
    mongodb_uri: str
    mongodb_database: str
    api_host: str
    api_port: int
    refresh_interval_seconds: int
    noaa_max_observation_age_seconds: int


settings = Settings(
    nasa_api_key=_optional_nasa_key(),
    nasa_donki_base_url=os.getenv(
        "NASA_DONKI_BASE_URL", "https://ccmc.gsfc.nasa.gov/DONKI-API"
    ).rstrip("/"),
    noaa_xray_live_url=os.getenv(
        "NOAA_XRAY_LIVE_URL",
        "https://services.swpc.noaa.gov/json/goes/primary/xrays-1-day.json",
    ),
    noaa_xray_history_url=os.getenv(
        "NOAA_XRAY_HISTORY_URL",
        "https://services.swpc.noaa.gov/json/goes/primary/xrays-7-day.json",
    ),
    noaa_probability_url=os.getenv(
        "NOAA_PROBABILITY_URL",
        "https://services.swpc.noaa.gov/json/solar_probabilities.json",
    ),
    noaa_rtsw_wind_url=os.getenv(
        "NOAA_RTSW_WIND_URL",
        "https://services.swpc.noaa.gov/json/rtsw/rtsw_wind_1m.json",
    ),
    noaa_rtsw_mag_url=os.getenv(
        "NOAA_RTSW_MAG_URL",
        "https://services.swpc.noaa.gov/json/rtsw/rtsw_mag_1m.json",
    ),
    supabase_db_url=os.getenv("SUPABASE_DB_URL") or None,
    mongodb_uri=os.getenv("MONGODB_URI", "mongodb://127.0.0.1:27017/"),
    mongodb_database=os.getenv("MONGODB_DATABASE", "solar_flare_db"),
    api_host=os.getenv("API_HOST", "127.0.0.1"),
    api_port=_positive_integer("API_PORT", 8000),
    refresh_interval_seconds=_positive_integer("REFRESH_INTERVAL_SECONDS", 60),
    noaa_max_observation_age_seconds=_positive_integer(
        "NOAA_MAX_OBSERVATION_AGE_SECONDS", 900
    ),
)
