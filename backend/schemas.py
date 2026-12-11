"""Pydantic response models for the solar monitoring API."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict


class ObservationResponse(BaseModel):
    """Public, secret-free representation of a GOES X-ray observation."""

    time_tag: str
    satellite: int | None = None
    flux: float
    observed_flux: float | None = None
    energy: str
    source: str = "NOAA SWPC"


class FlareClassificationResponse(BaseModel):
    flux: float
    flare_class: str
    subclass: float | None
    classification: str


class SolarCurrentResponse(BaseModel):
    observation: ObservationResponse
    classification: FlareClassificationResponse
    elevated_xray_activity: bool
    stored: bool
    observation_age_seconds: int
    stale: bool


class SolarHistoryResponse(BaseModel):
    count: int
    observations: list[ObservationResponse]
    source: str = "Supabase PostgreSQL"


class SolarStatusResponse(BaseModel):
    observation_count: int
    invalid_observation_count: int
    latest_observation: ObservationResponse | None
    latest_classification: FlareClassificationResponse | None
    percentage_change: float | None
    moving_averages: list[float]
    trend: str
    elevated_xray_activity: bool
    flare_event_status: str


class SolarProbabilityResponse(BaseModel):
    count: int
    forecasts: list[dict[str, Any]]
    source: str = "NOAA SWPC"
    retrieved_at: datetime


class SolarEventResponse(BaseModel):
    """Whitelisted public fields for events stored in PostgreSQL."""

    model_config = ConfigDict(extra="ignore")

    id: str
    event_id: str | None = None
    start_time: datetime | None = None
    end_time: datetime | None = None
    peak_time: datetime | None = None
    peak_flux: float | None = None
    flare_class: str | None = None
    source: str | None = None


class SolarEventsResponse(BaseModel):
    count: int
    events: list[SolarEventResponse]
    source: str = "Supabase PostgreSQL"


class DatabaseStatusResponse(BaseModel):
    connected: bool
    database: str


class HealthResponse(BaseModel):
    status: str
    database_connected: bool


class RefreshResponse(SolarCurrentResponse):
    refreshed: bool = True


class MLPredictionResponse(BaseModel):
    status: str
    reason: str | None = None
    prediction_horizon_minutes: int
    prediction_target: str
    threshold_class: str
    threshold_flux_w_m2: float
    label_source: str
    prediction: str | None = None
    probability: float | None = None
    prediction_time: datetime | None = None
    latest_observation_time: datetime | None = None
    observation_age_seconds: int | None = None
    model_validation_status: str = "unavailable"
    interpretation: str | None = None
    metrics: dict[str, Any] | None = None


class NASAIntegrationStatusResponse(BaseModel):
    configured: bool
    status: str
    last_checked_at: datetime | None = None
    message: str


class NASAEventsResponse(BaseModel):
    status: str
    count: int
    events: list[SolarEventResponse]
    message: str


class CMEEventResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    event_id: str
    start_time: datetime
    speed_km_s: float | None = None
    half_width: float | None = None
    latitude: float | None = None
    longitude: float | None = None
    source: str = "NASA DONKI"
    source_url: str | None = None
    event_type: str = "CME"


class CMEEventsResponse(BaseModel):
    status: str
    count: int
    events: list[CMEEventResponse]
    message: str


class LiveWindResponse(BaseModel):
    time_tag: str | None = None
    source: str | None = None
    active: bool = False
    speed_km_s: float | None = None
    density_cm3: float | None = None
    observation_age_seconds: int | None = None
    stale: bool = True
    status: str
    history: list[dict[str, Any]]


class LiveMagneticResponse(BaseModel):
    time_tag: str | None = None
    source: str | None = None
    active: bool = False
    bt_nT: float | None = None
    bz_gsm_nT: float | None = None
    bz_gse_nT: float | None = None
    observation_age_seconds: int | None = None
    stale: bool = True
    status: str
    history: list[dict[str, Any]]


class LiveSolarActivityResponse(BaseModel):
    checked_at: datetime
    refresh_interval_seconds: int
    xray: dict[str, Any]
    solar_wind: LiveWindResponse
    magnetic_field: LiveMagneticResponse


class EarthImageResponse(BaseModel):
    image_url: str
    captured_at: str
    caption: str
    source: str
