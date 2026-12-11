"""Parameterized persistence for Supabase PostgreSQL solar records."""

import hashlib
import json
import logging
import math
import re
import threading
import traceback
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Generator

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from backend.config import Settings, settings

OBSERVATIONS_COLLECTION = "solar_observations"
EVENTS_COLLECTION = "solar_events"
FORECASTS_COLLECTION = "solar_forecasts"
LOGS_COLLECTION = "system_logs"
_TABLE_NAMES = (
    OBSERVATIONS_COLLECTION,
    EVENTS_COLLECTION,
    FORECASTS_COLLECTION,
    LOGS_COLLECTION,
)
logger = logging.getLogger(__name__)
OBSERVATION_IMPORT_BATCH_SIZE = 2000
OBSERVATION_IMPORT_CONNECTION_BATCHES = 10
_DATABASE_URL_PATTERN = re.compile(r"(?i)\b(?:postgres(?:ql)?|https?)://[^\s'\"<>]+")
_SECRET_ASSIGNMENT_PATTERN = re.compile(
    r"(?i)\b(password|passwd|secret|api[_-]?key|token)(\s*[=:]\s*)"
    r"(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)"
)
_DATABASE_ERROR_LOGGED_ATTRIBUTE = "_solaris_database_error_logged"


def _sanitize_database_log_value(value: str) -> str:
    sanitized = _DATABASE_URL_PATTERN.sub("[REDACTED_URL]", value)
    return _SECRET_ASSIGNMENT_PATTERN.sub(r"\1\2[REDACTED]", sanitized)


def _log_database_error(
    exc: psycopg.Error, *, operation: str, statement: str | None = None
) -> None:
    if getattr(exc, _DATABASE_ERROR_LOGGED_ATTRIBUTE, False):
        return

    formatted_traceback = "".join(traceback.format_tb(exc.__traceback__))
    logger.error(
        "Supabase PostgreSQL failure operation=%s exception_class=%s "
        "sqlstate=%s message=%s statement=%s traceback=%s",
        operation,
        type(exc).__name__,
        exc.sqlstate or "unavailable",
        _sanitize_database_log_value(str(exc)),
        _sanitize_database_log_value(statement or "<connection or transaction>"),
        _sanitize_database_log_value(formatted_traceback),
    )
    setattr(exc, _DATABASE_ERROR_LOGGED_ATTRIBUTE, True)


def _execute(
    cursor: Any,
    statement: str,
    parameters: Any = None,
    *,
    operation: str,
) -> Any:
    try:
        return cursor.execute(statement, parameters)
    except psycopg.Error as exc:
        _log_database_error(exc, operation=operation, statement=statement)
        raise


_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS solar_observations (
        id BIGSERIAL PRIMARY KEY,
        observed_at TIMESTAMPTZ NOT NULL,
        satellite INTEGER,
        satellite_key INTEGER GENERATED ALWAYS AS (COALESCE(satellite, -1)) STORED,
        flux DOUBLE PRECISION NOT NULL CHECK (flux >= 0),
        observed_flux DOUBLE PRECISION,
        energy TEXT NOT NULL,
        source TEXT,
        quality_flag SMALLINT,
        time_tag TEXT,
        electron_correction DOUBLE PRECISION,
        raw_data JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        UNIQUE (observed_at, satellite_key, energy)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS solar_events (
        id BIGSERIAL PRIMARY KEY,
        dedupe_key TEXT NOT NULL UNIQUE,
        event_id TEXT,
        start_time TIMESTAMPTZ,
        peak_time TIMESTAMPTZ,
        end_time TIMESTAMPTZ,
        peak_flux DOUBLE PRECISION,
        flare_class TEXT,
        source TEXT,
        raw_data JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS solar_forecasts (
        id BIGSERIAL PRIMARY KEY,
        forecast_key TEXT NOT NULL UNIQUE,
        issued_at TIMESTAMPTZ,
        target_time TIMESTAMPTZ,
        horizon_minutes INTEGER,
        prediction_status TEXT,
        source TEXT,
        raw_data JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS system_logs (
        id BIGSERIAL PRIMARY KEY,
        level TEXT NOT NULL,
        message TEXT NOT NULL,
        context JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    "CREATE INDEX IF NOT EXISTS solar_observations_observed_at_idx ON solar_observations (observed_at DESC)",
    "CREATE INDEX IF NOT EXISTS solar_observations_source_idx ON solar_observations (source)",
   "CREATE INDEX IF NOT EXISTS solar_events_start_time_idx ON solar_events (start_time DESC)",
    "CREATE INDEX IF NOT EXISTS solar_events_source_idx ON solar_events (source)",
    "CREATE INDEX IF NOT EXISTS solar_events_source_event_id_idx ON solar_events (source, event_id)",
    "CREATE INDEX IF NOT EXISTS solar_forecasts_issued_target_idx ON solar_forecasts (issued_at DESC, target_time)",
    "CREATE INDEX IF NOT EXISTS solar_forecasts_source_idx ON solar_forecasts (source)",
    "CREATE INDEX IF NOT EXISTS system_logs_created_at_idx ON system_logs (created_at DESC)",
)


class DatabaseError(RuntimeError):
    """Raised when validation or a Supabase PostgreSQL operation fails."""


def _utc_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError as exc:
            raise DatabaseError("Record timestamp must be a valid ISO timestamp.") from exc
    else:
        raise DatabaseError("Record timestamp must be a datetime or ISO timestamp.")

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _finite_number(value: Any, field: str, *, required: bool = False) -> float | None:
    if value is None and not required:
        return None
    if isinstance(value, bool):
        raise DatabaseError(f"{field} must be a finite number.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise DatabaseError(f"{field} must be a finite number.") from exc
    if not math.isfinite(number):
        raise DatabaseError(f"{field} must be a finite number.")
    return number


def _json_safe(value: Any) -> Any:
    if isinstance(value, datetime):
        return _utc_datetime(value).isoformat()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _observation_record(observation: Mapping[str, Any]) -> dict[str, Any]:
    if observation.get("energy") != "0.1-0.8nm":
        raise DatabaseError("Only 0.1-0.8nm X-ray observations can be saved.")
    observed_at = _utc_datetime(
        observation.get("observed_at", observation.get("time_tag"))
    )
    flux = _finite_number(observation.get("flux"), "Observation flux", required=True)
    if flux is None or flux < 0:
        raise DatabaseError("Observation flux must be finite and non-negative.")
    satellite = observation.get("satellite")
    if satellite is not None and (
        isinstance(satellite, bool) or not isinstance(satellite, int)
    ):
        raise DatabaseError("Observation satellite must be an integer or None.")
    source = observation.get("source")
    if source is not None and not isinstance(source, str):
        raise DatabaseError("Observation source must be a string or None.")
    quality_flag = observation.get("quality_flag")
    if quality_flag is not None and (
        isinstance(quality_flag, bool) or not isinstance(quality_flag, int)
    ):
        raise DatabaseError("Observation quality_flag must be an integer or None.")
    return {
        "observed_at": observed_at,
        "satellite": satellite,
        "flux": flux,
        "observed_flux": _finite_number(
            observation.get("observed_flux"), "Observed flux"
        ),
        "energy": "0.1-0.8nm",
        "source": source,
        "quality_flag": quality_flag,
        "time_tag": observed_at.isoformat().replace("+00:00", "Z"),
        "electron_correction": _finite_number(
            observation.get("electron_correction"), "Electron correction"
        ),
        "created_at": (
            _utc_datetime(observation["created_at"])
            if observation.get("created_at") is not None
            else None
        ),
        "raw_data": Jsonb(_json_safe(dict(observation))),
    }


class SolarFlareDatabase:
    """Supabase PostgreSQL access using server-side credentials and bound SQL."""

    def __init__(self, config: Settings = settings) -> None:
        self.config = config
        self._schema_ready = False
        self._schema_lock = threading.Lock()

    @contextmanager
    def _connection(
        self, operation: str = "database_operation"
    ) -> Generator[Any, None, None]:
        if not self.config.supabase_db_url:
            raise DatabaseError("SUPABASE_DB_URL is not configured.")
        try:
            with psycopg.connect(
                self.config.supabase_db_url,
                connect_timeout=5,
                sslmode="require",
                row_factory=dict_row,
            ) as connection:
                if not self._schema_ready:
                    with self._schema_lock:
                        if not self._schema_ready:
                            with connection.cursor() as cursor:
                                for statement in _SCHEMA_STATEMENTS:
                                    _execute(
                                        cursor,
                                        statement,
                                        operation="initialize_schema",
                                    )
                            connection.commit()
                            self._schema_ready = True
                yield connection
        except psycopg.Error as exc:
            self._schema_ready = False
            _log_database_error(
                exc,
                operation=operation,
            )
            raise DatabaseError("Supabase PostgreSQL operation failed.") from exc

    def connect(self) -> None:
        """Verify connectivity and create the required tables and indexes."""
        with self._connection("check_connection") as connection:
            with connection.cursor() as cursor:
                _execute(cursor, "SELECT 1", operation="check_connection")
                cursor.fetchone()

    def connection_status(self) -> dict[str, Any]:
        """Report sanitized database connectivity; never return connection details."""
        try:
            self.connect()
        except DatabaseError as exc:
            return {
                "connected": False,
                "database": "Supabase PostgreSQL",
                "error": str(exc),
            }
        return {"connected": True, "database": "Supabase PostgreSQL"}

    def table_names(self) -> set[str]:
        self.connect()
        with self._connection("list_tables") as connection:
            with connection.cursor() as cursor:
                _execute(
                    cursor,
                    """
                    SELECT table_name
                    FROM information_schema.tables
                    WHERE table_schema = current_schema()
                      AND table_name = ANY(%s)
                    """,
                    (list(_TABLE_NAMES),),
                    operation="list_tables",
                )
                return {row["table_name"] for row in cursor.fetchall()}

    def _upsert_observation(self, observation: Mapping[str, Any]) -> bool:
        if not isinstance(observation, Mapping):
            raise DatabaseError("Observation must be a mapping.")
        row = _observation_record(observation)
        values = (
            row["observed_at"],
            row["satellite"],
            row["flux"],
            row["observed_flux"],
            row["energy"],
            row["source"],
            row["quality_flag"],
            row["time_tag"],
            row["electron_correction"],
            row["created_at"],
            row["raw_data"],
        )
        with self._connection("upsert_observation") as connection:
            with connection.cursor() as cursor:
                _execute(
                    cursor,
                    """
                    INSERT INTO solar_observations
                        (observed_at, satellite, flux, observed_flux, energy,
                         source, quality_flag, time_tag, electron_correction,
                         created_at, raw_data)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s,
                            COALESCE(%s, now()), %s)
                    ON CONFLICT (observed_at, satellite_key, energy) DO NOTHING
                    RETURNING id
                    """,
                    values,
                    operation="upsert_observation",
                )
                inserted = cursor.fetchone()
                if inserted is not None:
                    return True
                _execute(
                    cursor,
                    """
                    UPDATE solar_observations
                    SET flux = %s, observed_flux = %s, source = %s,
                        quality_flag = %s, time_tag = %s,
                        electron_correction = %s, raw_data = %s, updated_at = now()
                    WHERE observed_at = %s
                      AND satellite_key = COALESCE(%s, -1)
                      AND energy = %s
                    """,
                    (
                        row["flux"],
                        row["observed_flux"],
                        row["source"],
                        row["quality_flag"],
                        row["time_tag"],
                        row["electron_correction"],
                        row["raw_data"],
                        row["observed_at"],
                        row["satellite"],
                        row["energy"],
                    ),
                    operation="upsert_observation",
                )
                return False

    def save_observation(self, observation: Mapping[str, Any]) -> bool:
        """Upsert one validated observation and confirm the database write."""
        self._upsert_observation(observation)
        return True

    def import_observation(self, observation: Mapping[str, Any]) -> bool:
        """Upsert an observation and return whether it was newly inserted."""
        return self._upsert_observation(observation)

    @staticmethod
    def _prepare_observation_batch(
        observations: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        if not observations:
            return []
        if len(observations) > OBSERVATION_IMPORT_BATCH_SIZE:
            raise ValueError(
                f"Observation batches cannot exceed {OBSERVATION_IMPORT_BATCH_SIZE} records."
            )

        normalized: dict[
            tuple[datetime, int | None, str], tuple[dict[str, Any], dict[str, Any]]
        ] = {}
        for observation in observations:
            row = _observation_record(observation)
            identity = (row["observed_at"], row["satellite"], row["energy"])
            normalized[identity] = (row, _json_safe(dict(observation)))

        payload = [
            {
                "observed_at": row["observed_at"].isoformat(),
                "satellite": row["satellite"],
                "flux": row["flux"],
                "observed_flux": row["observed_flux"],
                "energy": row["energy"],
                "source": row["source"],
                "quality_flag": row["quality_flag"],
                "time_tag": row["time_tag"],
                "electron_correction": row["electron_correction"],
                "created_at": (
                    row["created_at"].isoformat()
                    if row["created_at"] is not None
                    else None
                ),
                "raw_data": raw_data,
            }
            for row, raw_data in normalized.values()
        ]
        return payload

    @staticmethod
    def _write_observation_batch(
        connection: Any,
        payload: list[dict[str, Any]],
        *,
        operation: str,
    ) -> int:
        recordset = """
            jsonb_to_recordset(%s::jsonb) AS incoming(
                observed_at timestamptz,
                satellite integer,
                flux double precision,
                observed_flux double precision,
                energy text,
                source text,
                quality_flag smallint,
                time_tag text,
                electron_correction double precision,
                created_at timestamptz,
                raw_data jsonb
            )
        """
        with connection.cursor() as cursor:
            _execute(
                cursor,
                f"""
                INSERT INTO solar_observations
                    (observed_at, satellite, flux, observed_flux, energy,
                     source, quality_flag, time_tag, electron_correction,
                     created_at, raw_data)
                SELECT observed_at, satellite, flux, observed_flux, energy,
                       source, quality_flag, time_tag, electron_correction,
                       COALESCE(created_at, now()), raw_data
                FROM {recordset}
                ON CONFLICT (observed_at, satellite_key, energy) DO UPDATE
                SET flux = EXCLUDED.flux,
                    observed_flux = EXCLUDED.observed_flux,
                    source = EXCLUDED.source,
                    quality_flag = EXCLUDED.quality_flag,
                    time_tag = EXCLUDED.time_tag,
                    electron_correction = EXCLUDED.electron_correction,
                    raw_data = EXCLUDED.raw_data,
                    updated_at = now()
                RETURNING (xmax = 0) AS inserted
                """,
                (Jsonb(payload),),
                operation=operation,
            )
            return sum(bool(row["inserted"]) for row in cursor.fetchall())

    def import_observation_batch(
        self, observations: Sequence[Mapping[str, Any]]
    ) -> dict[str, int]:
        """Upsert a bounded batch using one committed PostgreSQL transaction."""
        if not observations:
            return {"inserted": 0, "duplicates": 0}
        payload = self._prepare_observation_batch(observations)
        with self._connection("import_observation_batch") as connection:
            with connection.transaction():
                inserted = self._write_observation_batch(
                    connection, payload, operation="import_observation_batch"
                )
        return {
            "inserted": inserted,
            "duplicates": len(observations) - inserted,
        }

    def import_observation_batches(
        self, batches: Sequence[Sequence[Mapping[str, Any]]]
    ) -> list[dict[str, Any]]:
        """Commit bounded batches in short connection sessions with one retry."""
        if not batches:
            return []
        if any(len(batch) > OBSERVATION_IMPORT_BATCH_SIZE for batch in batches):
            raise ValueError(
                f"Observation batches cannot exceed {OBSERVATION_IMPORT_BATCH_SIZE} records."
            )

        results: list[dict[str, Any]] = []
        batch_index = 0
        retries: dict[int, int] = {}
        while batch_index < len(batches):
            connection_end = min(
                batch_index + OBSERVATION_IMPORT_CONNECTION_BATCHES, len(batches)
            )
            retry_connection = False
            try:
                with self._connection("import_observation_batches") as connection:
                    while batch_index < connection_end:
                        batch = batches[batch_index]
                        payload = self._prepare_observation_batch(batch)
                        error: psycopg.Error | None = None
                        try:
                            with connection.transaction():
                                inserted = self._write_observation_batch(
                                    connection,
                                    payload,
                                    operation="import_observation_batches",
                                )
                        except psycopg.Error as exc:
                            error = exc
                        if error is None:
                            results.append(
                                {
                                    "batch": batch_index + 1,
                                    "inserted": inserted,
                                    "duplicates": len(batch) - inserted,
                                    "failed": 0,
                                    "error": None,
                                }
                            )
                            retries.pop(batch_index, None)
                            batch_index += 1
                            continue

                        if retries.get(batch_index, 0) == 0:
                            retries[batch_index] = 1
                            retry_connection = True
                            break

                        logger.warning(
                            "NOAA observation batch failed (%s, SQLSTATE %s).",
                            type(error).__name__,
                            error.sqlstate or "unavailable",
                        )
                        results.append(
                            {
                                "batch": batch_index + 1,
                                "inserted": 0,
                                "duplicates": 0,
                                "failed": len(batch),
                                "error": (
                                    "Supabase PostgreSQL operation failed "
                                    f"({type(error).__name__}, "
                                    f"SQLSTATE {error.sqlstate or 'unavailable'})."
                                ),
                            }
                        )
                        retries.pop(batch_index, None)
                        batch_index += 1
            except DatabaseError as exc:
                if retries.get(batch_index, 0) == 0:
                    retries[batch_index] = 1
                    retry_connection = True
                else:
                    remaining = batches[batch_index:]
                    results.extend(
                        {
                            "batch": index + 1,
                            "inserted": 0,
                            "duplicates": 0,
                            "failed": len(batch),
                            "error": str(exc),
                        }
                        for index, batch in enumerate(
                            remaining, start=batch_index
                        )
                    )
                    break

            if retry_connection:
                continue
        return results

    def get_observations(
        self,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """Return matching observations in ascending UTC order."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer.")
        conditions: list[str] = []
        parameters: list[Any] = []
        if start_time is not None:
            conditions.append("observed_at >= %s")
            parameters.append(_utc_datetime(start_time))
        if end_time is not None:
            conditions.append("observed_at <= %s")
            parameters.append(_utc_datetime(end_time))
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        parameters.append(limit)
        self.connect()
        with self._connection("get_observations") as connection:
            with connection.cursor() as cursor:
                _execute(
                    cursor,
                    f"""
                    SELECT id, observed_at, satellite, flux, observed_flux, energy,
                           source, quality_flag, time_tag, electron_correction,
                           raw_data, created_at, updated_at
                    FROM solar_observations
                    {where}
                    ORDER BY observed_at DESC
                    LIMIT %s
                    """,
                    parameters,
                    operation="get_observations",
                )
                return list(reversed(cursor.fetchall()))

    def _upsert_event(self, event: Mapping[str, Any]) -> bool:
        if not isinstance(event, Mapping):
            raise DatabaseError("Event must be a mapping.")
        start_value = event.get("start_time", event.get("beginTime"))
        start_time = _utc_datetime(start_value) if start_value is not None else None
        source = event.get("source")
        if source is not None and not isinstance(source, str):
            raise DatabaseError("Event source must be a string or None.")
        event_id_value = event.get("event_id")
        if event_id_value is None and event.get("_id") is not None:
            event_id_value = str(event["_id"])
        event_id = str(event_id_value).strip() if event_id_value is not None else None
        if not event_id:
            event_id = None
        raw = _json_safe(dict(event))
        identity = f"{source or ''}:{event_id}" if event_id else json.dumps(
            raw, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        )
        dedupe_key = hashlib.sha256(identity.encode("utf-8")).hexdigest()

        def optional_time(*names: str) -> datetime | None:
            for name in names:
                if event.get(name) is not None:
                    return _utc_datetime(event[name])
            return None

        values = (
            dedupe_key,
            event_id,
            start_time,
            optional_time("peak_time", "peakTime"),
            optional_time("end_time", "endTime"),
            _finite_number(event.get("peak_flux"), "Peak flux"),
            event.get("flare_class", event.get("class_type", event.get("classType"))),
            source,
            (
                _utc_datetime(event["created_at"])
                if event.get("created_at") is not None
                else None
            ),
            Jsonb(raw),
        )
        with self._connection("upsert_event") as connection:
            with connection.cursor() as cursor:
                _execute(
                    cursor,
                    """
                    INSERT INTO solar_events
                        (dedupe_key, event_id, start_time, peak_time, end_time,
                         peak_flux, flare_class, source, created_at, raw_data)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s,
                            COALESCE(%s, now()), %s)
                    ON CONFLICT (dedupe_key) DO NOTHING
                    RETURNING id
                    """,
                    values,
                    operation="upsert_event",
                )
                if cursor.fetchone() is not None:
                    return True
                _execute(
                    cursor,
                    """
                    UPDATE solar_events
                    SET event_id = %s, start_time = %s, peak_time = %s,
                        end_time = %s, peak_flux = %s, flare_class = %s,
                        source = %s, raw_data = %s, updated_at = now()
                    WHERE dedupe_key = %s
                    """,
                    (*values[1:8], values[9], values[0]),
                    operation="upsert_event",
                )
                return False

    def save_event(self, event: Mapping[str, Any]) -> bool:
        """Upsert a timestamped authoritative event."""
        self._upsert_event(event)
        return True

    def import_event(self, event: Mapping[str, Any]) -> bool:
        """Upsert a legacy event and report whether it was newly inserted."""
        return self._upsert_event(event)

    def get_events(self, limit: int = 100) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer.")
        self.connect()
        with self._connection("get_events") as connection:
            with connection.cursor() as cursor:
                _execute(
                    cursor,
                    """
                    SELECT id, dedupe_key, event_id, start_time, peak_time, end_time,
                           peak_flux, flare_class, source, raw_data, created_at, updated_at
                    FROM solar_events
                    ORDER BY start_time DESC NULLS LAST
                    LIMIT %s
                    """,
                    (limit,),
                    operation="get_events",
                )
                events = []
                for row in cursor.fetchall():
                    event = dict(row.get("raw_data") or {})
                    event.update({key: value for key, value in row.items() if key != "raw_data"})
                    event["id"] = str(row["event_id"] or row["dedupe_key"])
                    events.append(event)
                return events

    def get_training_records(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        return self.get_observations(limit=1_000_000), self.get_events(limit=1_000_000)

    def delete_test_observation(
        self, *, observed_at: datetime, satellite: int, source: str
    ) -> bool:
        with self._connection("delete_test_observation") as connection:
            with connection.cursor() as cursor:
                _execute(
                    cursor,
                    """
                    DELETE FROM solar_observations
                    WHERE observed_at = %s AND satellite = %s
                      AND energy = %s AND source = %s
                    RETURNING id
                    """,
                    (_utc_datetime(observed_at), satellite, "0.1-0.8nm", source),
                    operation="delete_test_observation",
                )
                return cursor.fetchone() is not None

    def save_forecast(self, forecast: Mapping[str, Any]) -> bool:
        if not isinstance(forecast, Mapping):
            raise DatabaseError("Forecast must be a mapping.")
        raw = _json_safe(dict(forecast))
        issued_at = (
            _utc_datetime(forecast["issued_at"]) if forecast.get("issued_at") else None
        )
        target_time = (
            _utc_datetime(forecast["target_time"]) if forecast.get("target_time") else None
        )
        horizon = forecast.get("horizon_minutes")
        key_value = (forecast.get("source"), issued_at, target_time, horizon, raw)
        forecast_key = hashlib.sha256(
            json.dumps(_json_safe(key_value), sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        with self._connection("save_forecast") as connection:
            with connection.cursor() as cursor:
                _execute(
                    cursor,
                    """
                    INSERT INTO solar_forecasts
                        (forecast_key, issued_at, target_time, horizon_minutes,
                         prediction_status, source, raw_data)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (forecast_key) DO UPDATE SET
                        prediction_status = EXCLUDED.prediction_status,
                        raw_data = EXCLUDED.raw_data,
                        updated_at = now()
                    """,
                    (
                        forecast_key,
                        issued_at,
                        target_time,
                        horizon,
                        forecast.get("prediction_status", forecast.get("status")),
                        forecast.get("source"),
                        Jsonb(raw),
                    ),
                    operation="save_forecast",
                )
        return True

    def save_system_log(
        self, level: str, message: str, context: Mapping[str, Any] | None = None
    ) -> None:
        with self._connection("save_system_log") as connection:
            with connection.cursor() as cursor:
                _execute(
                    cursor,
                    """
                    INSERT INTO system_logs (level, message, context)
                    VALUES (%s, %s, %s)
                    """,
                    (level, message, Jsonb(_json_safe(context or {}))),
                    operation="save_system_log",
                )


database = SolarFlareDatabase()


def get_connection_status() -> dict[str, Any]:
    return database.connection_status()


def save_observation(observation: Mapping[str, Any]) -> bool:
    return database.save_observation(observation)


def get_observations(
    start_time: datetime | None = None,
    end_time: datetime | None = None,
    limit: int = 1000,
) -> list[dict[str, Any]]:
    return database.get_observations(start_time, end_time, limit)


def save_event(event: Mapping[str, Any]) -> bool:
    return database.save_event(event)


def get_events(limit: int = 100) -> list[dict[str, Any]]:
    return database.get_events(limit)


def close_database() -> None:
    """Connections are scoped per operation, so there is no persistent handle."""
