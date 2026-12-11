"""FastAPI application for solar flare monitoring."""

import logging
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from backend.database import (
    DatabaseError,
    get_events,
    get_connection_status,
    get_observations,
    save_event,
    save_observation,
)
from backend.config import settings
from backend.nasa_service import NASAServiceError, nasa_service
from backend.noaa_service import NOAAServiceError, noaa_service
from backend.prediction_service import get_observed_threshold_prediction
from backend.schemas import (
    DatabaseStatusResponse,
    CMEEventsResponse,
    CMEEventResponse,
    EarthImageResponse,
    FlareClassificationResponse,
    HealthResponse,
    LiveMagneticResponse,
    LiveSolarActivityResponse,
    LiveWindResponse,
    MLPredictionResponse,
    NASAEventsResponse,
    NASAIntegrationStatusResponse,
    ObservationResponse,
    RefreshResponse,
    SolarCurrentResponse,
    SolarEventResponse,
    SolarEventsResponse,
    SolarHistoryResponse,
    SolarProbabilityResponse,
    SolarStatusResponse,
)
from backend.solar_analysis import (
    analyze_recent_observations,
    classify_xray_flux,
)

API_DESCRIPTION = """
Read live NOAA GOES X-ray data, inspect persisted observations and solar
activity, and check the health of the Supabase PostgreSQL connection. The API never
returns application environment variables or API keys. The ML prediction target
is whether observed GOES X-ray flux crosses upward to C1.0 within 60 minutes; it is not a
prediction of flare-event catalog onset.
"""
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Solar Flare Monitoring API",
    description=API_DESCRIPTION,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "https://solar-flare-monitoring-system-1.onrender.com",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _observation_response(observation: dict[str, Any]) -> ObservationResponse:
    time_tag = observation.get("time_tag")
    if not time_tag and isinstance(observation.get("observed_at"), datetime):
        time_tag = observation["observed_at"].isoformat().replace("+00:00", "Z")
    return ObservationResponse(
        time_tag=time_tag,
        satellite=observation.get("satellite"),
        flux=observation["flux"],
        observed_flux=observation.get("observed_flux"),
        energy=observation["energy"],
        source=observation.get("source", "NOAA SWPC"),
    )


def _classification_response(flux: float) -> FlareClassificationResponse:
    classification = classify_xray_flux(flux)
    class_name = classification["class"]
    subclass = classification["subclass"]
    return FlareClassificationResponse(
        flux=classification["flux"],
        flare_class=class_name,
        subclass=subclass,
        classification=classification["classification"],
    )


def _fetch_and_store_current() -> SolarCurrentResponse:
    try:
        observation = noaa_service.fetch_latest_observation()
    except NOAAServiceError as exc:
        logger.warning("NOAA live observation fetch failed.")
        raise HTTPException(
            status_code=503,
            detail={"code": "noaa_unavailable", "message": str(exc)},
        ) from exc

    try:
        stored = save_observation(observation)
    except DatabaseError as exc:
        message = str(exc)
        if "configured" in message.lower():
            logger.warning(
                "NOAA live observation could not be stored because the database is not configured; returning the live reading without persistence."
            )
            stored = False
        else:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "database_write_failed",
                    "message": "NOAA data was fetched but could not be stored.",
                },
            ) from exc
    if not stored:
        logger.warning(
            "NOAA live observation was not confirmed in the database; returning the live reading without persistence."
        )
        stored = False

    flux = observation["flux"]
    try:
        observed_at = datetime.fromisoformat(
            observation["time_tag"].replace("Z", "+00:00")
        )
        if observed_at.tzinfo is None:
            observed_at = observed_at.replace(tzinfo=timezone.utc)
        age_seconds = int(
            (datetime.now(timezone.utc) - observed_at.astimezone(timezone.utc)).total_seconds()
        )
    except (KeyError, TypeError, ValueError) as exc:
        logger.error("NOAA service returned an invalid observation timestamp.")
        raise HTTPException(
            status_code=502,
            detail={
                "code": "invalid_noaa_timestamp",
                "message": "NOAA returned an observation with an invalid timestamp.",
            },
        ) from exc
    stale = (
        age_seconds > settings.noaa_max_observation_age_seconds
        or age_seconds < -60
    )
    if stale:
        logger.warning("Latest NOAA observation is stale or future-dated.")
    activity = analyze_recent_observations([observation])
    return SolarCurrentResponse(
        observation=_observation_response(observation),
        classification=_classification_response(flux),
        elevated_xray_activity=activity["elevated_xray_activity"],
        stored=stored,
        observation_age_seconds=max(0, age_seconds),
        stale=stale,
    )


def _database_unavailable(exc: DatabaseError) -> HTTPException:
    return HTTPException(
        status_code=503,
        detail={"code": "database_unavailable", "message": str(exc)},
    )


@app.get("/", tags=["General"])
def root() -> dict[str, str]:
    """Return API identity and links to interactive documentation."""
    return {
        "service": "Solar Flare Monitoring API",
        "status": "available",
        "documentation": "/docs",
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
def health() -> HealthResponse:
    """Check API liveness and local database connectivity."""
    status = get_connection_status()
    connected = status["connected"]
    return HealthResponse(
        status="healthy" if connected else "degraded",
        database_connected=connected,
    )


@app.get(
    "/api/solar/current",
    response_model=SolarCurrentResponse,
    tags=["Solar"],
)
def current_solar_reading() -> SolarCurrentResponse:
    """Fetch the latest NOAA X-ray reading, classify it, and persist it."""
    return _fetch_and_store_current()


@app.get(
    "/api/solar/history",
    response_model=SolarHistoryResponse,
    tags=["Solar"],
)
def solar_history(
    start_time: datetime | None = Query(
        default=None, description="Optional inclusive UTC lower bound."
    ),
    end_time: datetime | None = Query(
        default=None, description="Optional inclusive UTC upper bound."
    ),
    limit: int = Query(default=500, ge=1, le=5000),
) -> SolarHistoryResponse:
    """Return persisted NOAA observations, optionally bounded by time."""
    if start_time and end_time and start_time > end_time:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "invalid_time_range",
                "message": "start_time must be earlier than or equal to end_time.",
            },
        )
    try:
        observations = get_observations(start_time, end_time, limit)
    except DatabaseError as exc:
        raise _database_unavailable(exc) from exc
    records = [_observation_response(item) for item in observations]
    return SolarHistoryResponse(count=len(records), observations=records)


@app.get(
    "/api/solar/status",
    response_model=SolarStatusResponse,
    tags=["Solar"],
)
def solar_status(
    limit: int = Query(default=500, ge=1, le=5000),
) -> SolarStatusResponse:
    """Summarize recent persisted flux, classification, and activity trend."""
    try:
        observations = get_observations(limit=limit)
    except DatabaseError as exc:
        raise _database_unavailable(exc) from exc

    analysis = analyze_recent_observations(observations)
    latest = analysis["latest_observation"]
    latest_observation = _observation_response(latest) if latest else None
    classification = analysis["latest_classification"]
    latest_classification = (
        FlareClassificationResponse(
            flux=classification["flux"],
            flare_class=classification["class"],
            subclass=classification["subclass"],
            classification=classification["classification"],
        )
        if classification
        else None
    )
    return SolarStatusResponse(
        observation_count=analysis["observation_count"],
        invalid_observation_count=analysis["invalid_observation_count"],
        latest_observation=latest_observation,
        latest_classification=latest_classification,
        percentage_change=analysis["percentage_change"],
        moving_averages=analysis["moving_averages"],
        trend=analysis["trend"],
        elevated_xray_activity=analysis["elevated_xray_activity"],
        flare_event_status=analysis["flare_event_status"],
    )


@app.get(
    "/api/solar/probabilities",
    response_model=SolarProbabilityResponse,
    tags=["Solar"],
)
def solar_probabilities() -> SolarProbabilityResponse:
    """Fetch the official NOAA solar probability forecast."""
    try:
        forecasts = noaa_service.fetch_probability_forecast()
    except NOAAServiceError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": "noaa_unavailable", "message": str(exc)},
        ) from exc
    return SolarProbabilityResponse(
        count=len(forecasts),
        forecasts=forecasts,
        retrieved_at=datetime.now(timezone.utc),
    )


def _observation_age(record: dict[str, Any]) -> tuple[int | None, bool]:
    time_tag = record.get("time_tag")
    if not isinstance(time_tag, str):
        return None, True
    try:
        observed_at = datetime.fromisoformat(time_tag.replace("Z", "+00:00"))
        if observed_at.tzinfo is None:
            observed_at = observed_at.replace(tzinfo=timezone.utc)
        age_seconds = int(
            (datetime.now(timezone.utc) - observed_at.astimezone(timezone.utc)).total_seconds()
        )
    except (TypeError, ValueError):
        return None, True
    stale = age_seconds > settings.noaa_max_observation_age_seconds or age_seconds < -60
    return max(0, age_seconds), stale


@app.get(
    "/api/solar/live",
    response_model=LiveSolarActivityResponse,
    tags=["Solar"],
)
def live_solar_activity() -> LiveSolarActivityResponse:
    """Return measured NOAA GOES, RTSW plasma, and RTSW magnetic-field data."""
    checked_at = datetime.now(timezone.utc)

    xray_history: list[dict[str, Any]] = []
    xray_observation: dict[str, Any] | None = None
    try:
        xray_history = noaa_service.fetch_recent_observations()
        xray_observation = xray_history[-1]
    except NOAAServiceError as exc:
        logger.warning("NOAA GOES live feed failed: %s", exc)

    xray: dict[str, Any] = {
        "status": "available" if xray_observation else "unavailable",
        "observation": xray_observation,
        "history": xray_history,
    }
    if xray_observation:
        age_seconds, stale = _observation_age(xray_observation)
        xray["observation_age_seconds"] = age_seconds
        xray["stale"] = stale
        xray["status"] = "stale" if stale else "available"

    wind_history: list[dict[str, Any]] = []
    wind_observation: dict[str, Any] | None = None
    try:
        wind_history = noaa_service.fetch_recent_solar_wind()
        active_wind = [item for item in wind_history if item["active"]]
        wind_observation = active_wind[-1] if active_wind else wind_history[-1]
    except NOAAServiceError as exc:
        logger.warning("NOAA RTSW plasma feed failed: %s", exc)

    if wind_observation:
        age_seconds, stale = _observation_age(wind_observation)
        wind_status = "stale" if stale else "available"
    else:
        age_seconds, stale = None, True
        wind_status = "unavailable"
    solar_wind = LiveWindResponse(
        time_tag=wind_observation.get("time_tag") if wind_observation else None,
        source=wind_observation.get("source") if wind_observation else None,
        active=wind_observation.get("active", False) if wind_observation else False,
        speed_km_s=wind_observation.get("speed_km_s") if wind_observation else None,
        density_cm3=wind_observation.get("density_cm3") if wind_observation else None,
        observation_age_seconds=age_seconds,
        stale=stale,
        status=wind_status,
        history=wind_history,
    )

    mag_history: list[dict[str, Any]] = []
    mag_observation: dict[str, Any] | None = None
    try:
        mag_history = noaa_service.fetch_recent_magnetic_field()
        active_mag = [item for item in mag_history if item["active"]]
        mag_observation = active_mag[-1] if active_mag else mag_history[-1]
    except NOAAServiceError as exc:
        logger.warning("NOAA RTSW magnetic-field feed failed: %s", exc)

    if mag_observation:
        age_seconds, stale = _observation_age(mag_observation)
        mag_status = "stale" if stale else "available"
    else:
        age_seconds, stale = None, True
        mag_status = "unavailable"
    magnetic_field = LiveMagneticResponse(
        time_tag=mag_observation.get("time_tag") if mag_observation else None,
        source=mag_observation.get("source") if mag_observation else None,
        active=mag_observation.get("active", False) if mag_observation else False,
        bt_nT=mag_observation.get("bt_nT") if mag_observation else None,
        bz_gsm_nT=mag_observation.get("bz_gsm_nT") if mag_observation else None,
        bz_gse_nT=mag_observation.get("bz_gse_nT") if mag_observation else None,
        observation_age_seconds=age_seconds,
        stale=stale,
        status=mag_status,
        history=mag_history,
    )

    return LiveSolarActivityResponse(
        checked_at=checked_at,
        refresh_interval_seconds=settings.refresh_interval_seconds,
        xray=xray,
        solar_wind=solar_wind,
        magnetic_field=magnetic_field,
    )


@app.get(
    "/api/solar/events",
    response_model=SolarEventsResponse,
    tags=["Solar"],
)
def solar_events(
    limit: int = Query(default=100, ge=1, le=1000),
) -> SolarEventsResponse:
    """Return solar events already stored in Supabase PostgreSQL."""
    try:
        documents = get_events(limit)
    except DatabaseError as exc:
        raise _database_unavailable(exc) from exc

    events = [
        SolarEventResponse(
            id=str(document["id"]),
            **{
                key: document[key]
                for key in (
                    "event_id",
                    "start_time",
                    "end_time",
                    "peak_time",
                    "peak_flux",
                    "flare_class",
                    "source",
                )
                if key in document
            },
        )
        for document in documents
    ]
    return SolarEventsResponse(count=len(events), events=events)


@app.get(
    "/api/database/status",
    response_model=DatabaseStatusResponse,
    tags=["Database"],
)
def database_status() -> DatabaseStatusResponse:
    """Report Supabase PostgreSQL connectivity without exposing connection details."""
    status = get_connection_status()
    return DatabaseStatusResponse(
        connected=status["connected"],
        database=status["database"],
    )


@app.post(
    "/api/solar/refresh",
    response_model=RefreshResponse,
    tags=["Solar"],
)
def refresh_solar_data() -> RefreshResponse:
    """Fetch and persist the newest NOAA X-ray observation immediately."""
    result = _fetch_and_store_current()
    return RefreshResponse(**result.model_dump(), refreshed=True)


@app.get(
    "/api/ml/prediction",
    response_model=MLPredictionResponse,
    tags=["Machine Learning"],
)
def ml_prediction() -> MLPredictionResponse:
    """Return only a validated outlook for future observed GOES X-ray threshold crossings."""
    return MLPredictionResponse(**get_observed_threshold_prediction())


@app.get(
    "/api/nasa/status",
    response_model=NASAIntegrationStatusResponse,
    tags=["NASA"],
)
def nasa_status() -> NASAIntegrationStatusResponse:
    """Return sanitized NASA DONKI configuration and most recent request status."""
    return NASAIntegrationStatusResponse(**nasa_service.get_status())


@app.get(
    "/api/nasa/events",
    response_model=NASAEventsResponse,
    tags=["NASA"],
)
def nasa_events() -> NASAEventsResponse:
    """Fetch official DONKI flare events and upsert them into Supabase PostgreSQL."""
    try:
        events = nasa_service.fetch_flare_events()
    except NASAServiceError as exc:
        logger.info("NASA DONKI events are unavailable (%s).", exc.code)
        status = nasa_service.get_status()
        return NASAEventsResponse(
            status=status["status"],
            count=0,
            events=[],
            message=str(exc),
        )

    try:
        for event in events:
            save_event(event)
    except DatabaseError as exc:
        logger.error("Could not persist NASA DONKI events.")
        raise HTTPException(
            status_code=503,
            detail={
                "code": "database_write_failed",
                "message": "NASA events were fetched but could not be stored.",
            },
        ) from exc

    public_events = [
        SolarEventResponse(
            id=event["event_id"],
            event_id=event["event_id"],
            start_time=event["start_time"],
            peak_time=event.get("peak_time"),
            end_time=event.get("end_time"),
            peak_flux=event.get("peak_flux"),
            flare_class=event["flare_class"],
            source=event["source"],
        )
        for event in events
    ]
    return NASAEventsResponse(
        status="available",
        count=len(public_events),
        events=public_events,
        message="Events returned directly by NASA DONKI.",
    )


@app.get(
    "/api/earth/image",
    response_model=EarthImageResponse,
    tags=["Earth"],
)
def latest_earth_image() -> EarthImageResponse:
    """Return the latest NASA DSCOVR EPIC natural-image metadata and archive URL."""
    try:
        image = nasa_service.fetch_latest_epic_image()
    except NASAServiceError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": "epic_unavailable", "message": str(exc)},
        ) from exc
    return EarthImageResponse(**image)


@app.get(
    "/api/nasa/cme-events",
    response_model=CMEEventsResponse,
    tags=["NASA"],
)
def nasa_cme_events() -> CMEEventsResponse:
    """Fetch official NASA DONKI CME records."""
    try:
        events = nasa_service.fetch_cme_events()
    except NASAServiceError as exc:
        return CMEEventsResponse(
            status="unavailable",
            count=0,
            events=[],
            message=str(exc),
        )

    public_events = [
        CMEEventResponse(
            event_id=event["event_id"],
            start_time=event["start_time"],
            speed_km_s=event.get("speed_km_s"),
            half_width=event.get("half_width"),
            latitude=event.get("latitude"),
            longitude=event.get("longitude"),
            source=event["source"],
            source_url=event.get("source_url"),
            event_type="CME",
        )
        for event in events
    ]
    return CMEEventsResponse(
        status="available",
        count=len(public_events),
        events=public_events,
        message="CME event records returned directly by NASA DONKI.",
    )
