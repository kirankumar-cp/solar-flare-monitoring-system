"""Optional NASA DONKI flare-event client with sanitized status and caching."""

import logging
import math
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import requests

from backend.config import Settings, settings

REQUEST_TIMEOUT_SECONDS = 12
EVENT_CACHE_SECONDS = 300
DEFAULT_EVENT_LOOKBACK_DAYS = 30
MAX_EVENT_QUERY_DAYS = 60
_FLARE_CLASS_PATTERN = re.compile(r"^[ABCMX]\d+(?:\.\d+)?$", re.IGNORECASE)
logger = logging.getLogger(__name__)


class NASAServiceError(RuntimeError):
    """Raised when an enabled NASA DONKI request cannot be used."""

    def __init__(self, code: str, message: str, retry_after: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.retry_after = retry_after


class NASAService:
    """Fetch authentic NASA DONKI FLR and CME events; no key is needed when disabled."""

    def __init__(
        self,
        config: Settings = settings,
        session: requests.Session | None = None,
    ) -> None:
        self.config = config
        self.session = session or requests.Session()
        self._lock = threading.Lock()
        self._cached_events: list[dict[str, Any]] | None = None
        self._cache_expires_at = 0.0
        self._last_status: dict[str, Any] = {
            "status": "configured" if config.nasa_donki_base_url else "disabled",
            "last_checked_at": None,
            "message": (
                "NASA DONKI is configured but has not been checked."
                if config.nasa_donki_base_url
                else "NASA DONKI is not configured; NOAA monitoring remains active."
            ),
        }

    @property
    def configured(self) -> bool:
        return bool(self.config.nasa_donki_base_url)

    def get_status(self) -> dict[str, Any]:
        """Return safe integration status; never return a key, URL, or headers."""
        with self._lock:
            return {
                "configured": self.configured,
                **self._last_status,
            }

    def fetch_latest_epic_image(self) -> dict[str, Any]:
        """Fetch metadata for the latest NASA DSCOVR EPIC natural-color image."""
        url = "https://epic.gsfc.nasa.gov/api/natural"
        try:
            response = self.session.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
            response.raise_for_status()
            payload = response.json()
        except requests.Timeout as exc:
            raise NASAServiceError("timeout", "NASA EPIC request timed out.") from exc
        except requests.ConnectionError as exc:
            raise NASAServiceError("network_error", "Could not connect to NASA EPIC.") from exc
        except requests.HTTPError as exc:
            status_code = exc.response.status_code if exc.response is not None else None
            raise NASAServiceError(
                "http_error",
                f"NASA EPIC returned HTTP status {status_code or 'unknown'}.",
            ) from exc
        except (requests.RequestException, ValueError) as exc:
            raise NASAServiceError(
                "invalid_response", "NASA EPIC observation could not be retrieved."
            ) from exc

        if not isinstance(payload, list) or not payload:
            raise NASAServiceError(
                "invalid_response", "NASA EPIC returned no natural-image records."
            )
        record = payload[0]
        if not isinstance(record, dict):
            raise NASAServiceError(
                "invalid_response", "NASA EPIC returned an invalid image record."
            )
        image_name = record.get("image")
        captured = record.get("date")
        if not isinstance(image_name, str) or not isinstance(captured, str):
            raise NASAServiceError(
                "invalid_response", "NASA EPIC image metadata is incomplete."
            )
        try:
            captured_dt = datetime.strptime(captured, "%Y-%m-%d %H:%M:%S").replace(
                tzinfo=timezone.utc
            )
            year, month, day = captured_dt.strftime("%Y"), captured_dt.strftime("%m"), captured_dt.strftime("%d")
        except ValueError as exc:
            raise NASAServiceError(
                "invalid_response", "NASA EPIC observation timestamp is invalid."
            ) from exc
        return {
            "image_url": f"https://epic.gsfc.nasa.gov/archive/natural/{year}/{month}/{day}/png/{image_name}.png",
            "captured_at": captured_dt.isoformat().replace("+00:00", "Z"),
            "caption": record.get("caption") if isinstance(record.get("caption"), str) else "NASA DSCOVR EPIC Earth observation",
            "source": "NASA DSCOVR EPIC",
        }

    @staticmethod
    def _parse_utc(value: Any) -> datetime | None:
        if not isinstance(value, str) or not value.strip():
            return None
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    def _set_status(
        self, status: str, message: str, checked_at: datetime | None = None
    ) -> None:
        with self._lock:
            self._last_status = {
                "status": status,
                "last_checked_at": (checked_at or datetime.now(timezone.utc)).isoformat(),
                "message": message,
            }

    def fetch_flare_events(
        self, *, start_date: datetime | None = None, end_date: datetime | None = None
    ) -> list[dict[str, Any]]:
        """Fetch authentic DONKI FLR records in a bounded UTC date interval."""
        if not self.configured:
            self._set_status(
                "disabled",
                "NASA DONKI base URL is not configured; NOAA monitoring remains active.",
            )
            raise NASAServiceError(
                "not_configured", "NASA DONKI endpoint is not configured."
            )

        now = datetime.now(timezone.utc)
        end = self._normalize_date(end_date) if end_date else now
        start = self._normalize_date(start_date) if start_date else end - timedelta(
            days=DEFAULT_EVENT_LOOKBACK_DAYS
        )
        if start is None or end is None or start > end:
            raise NASAServiceError(
                "invalid_date_range", "NASA event date range is invalid."
            )
        if end - start > timedelta(days=MAX_EVENT_QUERY_DAYS):
            raise NASAServiceError(
                "invalid_date_range",
                f"NASA event date range cannot exceed {MAX_EVENT_QUERY_DAYS} days.",
            )

        if start_date is None and end_date is None:
            with self._lock:
                if (
                    self._cached_events is not None
                    and self._cache_expires_at > time.monotonic()
                ):
                    return [event.copy() for event in self._cached_events]

        url = f"{self.config.nasa_donki_base_url}/get/FLR"
        params = {
            "startDate": start.date().isoformat(),
            "endDate": end.date().isoformat(),
        }
        try:
            response = self.session.get(
                url, params=params, timeout=REQUEST_TIMEOUT_SECONDS
            )
            response.raise_for_status()
        except requests.Timeout as exc:
            logger.warning("NASA DONKI request timed out.")
            self._set_status("unavailable", "NASA DONKI request timed out.")
            raise NASAServiceError(
                "timeout", "NASA DONKI is temporarily unavailable (request timed out)."
            ) from exc
        except requests.ConnectionError as exc:
            logger.warning("Could not connect to NASA DONKI.")
            self._set_status("unavailable", "Could not connect to NASA DONKI.")
            raise NASAServiceError(
                "network_error", "Could not connect to NASA DONKI."
            ) from exc
        except requests.HTTPError as exc:
            status_code = exc.response.status_code if exc.response is not None else None
            retry_after = (
                exc.response.headers.get("Retry-After")
                if exc.response is not None
                else None
            )
            if status_code == 404:
                code = "endpoint_not_found"
                message = "NASA DONKI endpoint was not found (HTTP 404)."
                status = "not_found"
            elif status_code in (401, 403):
                code = "access_denied"
                message = f"NASA DONKI denied access (HTTP {status_code})."
                status = "access_denied"
            elif status_code == 429:
                code = "rate_limited"
                message = "NASA DONKI rate limit reached; try again later."
                status = "rate_limited"
            else:
                code = "http_error"
                message = f"NASA DONKI returned HTTP status {status_code or 'unknown'}."
                status = "unavailable"
            logger.warning("NASA DONKI request failed with HTTP status %s.", status_code)
            self._set_status(status, message)
            raise NASAServiceError(code, message, retry_after) from exc
        except requests.RequestException as exc:
            logger.warning("NASA DONKI request failed due to a network error.")
            self._set_status("unavailable", "NASA DONKI request failed due to a network error.")
            raise NASAServiceError(
                "network_error", "NASA DONKI request failed due to a network error."
            ) from exc

        try:
            payload = response.json()
        except (requests.exceptions.JSONDecodeError, ValueError) as exc:
            logger.warning("NASA DONKI returned invalid JSON.")
            self._set_status("unavailable", "NASA DONKI returned invalid JSON.")
            raise NASAServiceError("invalid_response", "NASA DONKI returned invalid JSON.") from exc

        if not isinstance(payload, list):
            self._set_status("unavailable", "NASA DONKI returned an unexpected response.")
            raise NASAServiceError(
                "invalid_response", "NASA DONKI returned an unexpected response."
            )

        events = [
            event
            for record in payload
            if (event := self._normalize_event(record)) is not None
        ]
        checked_at = datetime.now(timezone.utc)
        self._set_status("available", "NASA DONKI is responding.", checked_at)
        if start_date is None and end_date is None:
            with self._lock:
                self._cached_events = [event.copy() for event in events]
                self._cache_expires_at = time.monotonic() + EVENT_CACHE_SECONDS
        return events

    def fetch_cme_events(
        self, *, start_date: datetime | None = None, end_date: datetime | None = None
    ) -> list[dict[str, Any]]:
        """Fetch authentic NASA DONKI coronal-mass-ejection records."""
        if not self.configured:
            raise NASAServiceError(
                "not_configured", "NASA DONKI endpoint is not configured."
            )

        now = datetime.now(timezone.utc)
        end = self._normalize_date(end_date) if end_date else now
        start = self._normalize_date(start_date) if start_date else end - timedelta(
            days=DEFAULT_EVENT_LOOKBACK_DAYS
        )
        if start is None or end is None or start > end:
            raise NASAServiceError(
                "invalid_date_range", "NASA CME event date range is invalid."
            )
        if end - start > timedelta(days=MAX_EVENT_QUERY_DAYS):
            raise NASAServiceError(
                "invalid_date_range",
                f"NASA event date range cannot exceed {MAX_EVENT_QUERY_DAYS} days.",
            )

        url = f"{self.config.nasa_donki_base_url}/get/CME"
        params = {
            "startDate": start.date().isoformat(),
            "endDate": end.date().isoformat(),
        }
        try:
            response = self.session.get(
                url, params=params, timeout=REQUEST_TIMEOUT_SECONDS
            )
            response.raise_for_status()
        except requests.Timeout as exc:
            raise NASAServiceError(
                "timeout", "NASA DONKI CME request timed out."
            ) from exc
        except requests.ConnectionError as exc:
            raise NASAServiceError(
                "network_error", "Could not connect to NASA DONKI for CME events."
            ) from exc
        except requests.HTTPError as exc:
            status_code = exc.response.status_code if exc.response is not None else None
            raise NASAServiceError(
                "http_error",
                f"NASA DONKI returned HTTP status {status_code or 'unknown'} for CME events.",
            ) from exc
        except requests.RequestException as exc:
            raise NASAServiceError(
                "network_error", "NASA DONKI CME request failed due to a network error."
            ) from exc

        try:
            payload = response.json()
        except (requests.exceptions.JSONDecodeError, ValueError) as exc:
            raise NASAServiceError(
                "invalid_response", "NASA DONKI returned invalid CME JSON."
            ) from exc
        if not isinstance(payload, list):
            raise NASAServiceError(
                "invalid_response", "NASA DONKI returned an unexpected CME response."
            )

        events: list[dict[str, Any]] = []
        for record in payload:
            if not isinstance(record, dict):
                continue
            event_id = record.get("activityID")
            start_time = self._parse_utc(record.get("startTime"))
            if not isinstance(event_id, str) or not event_id.strip() or start_time is None:
                continue
            event: dict[str, Any] = {
                "event_id": event_id.strip(),
                "start_time": start_time,
                "source": "NASA DONKI",
                "event_type": "CME",
            }
            link = record.get("link")
            if isinstance(link, str):
                event["source_url"] = link
            for field, source_field in (
                ("half_width", "halfWidth"),
                ("speed_km_s", "speed"),
                ("latitude", "latitude"),
                ("longitude", "longitude"),
            ):
                value = record.get(source_field)
                if value is not None and not isinstance(value, bool):
                    try:
                        number = float(value)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(number):
                        event[field] = number
            events.append(event)
        events.sort(key=lambda item: item["start_time"], reverse=True)
        return events

    @staticmethod
    def _normalize_date(value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    @classmethod
    def _normalize_event(cls, record: Any) -> dict[str, Any] | None:
        if not isinstance(record, dict):
            return None
        event_id = record.get("flrID")
        flare_class = record.get("classType")
        begin_time = cls._parse_utc(record.get("beginTime"))
        if (
            not isinstance(event_id, str)
            or not event_id.strip()
            or not isinstance(flare_class, str)
            or not _FLARE_CLASS_PATTERN.fullmatch(flare_class.strip())
            or begin_time is None
        ):
            return None

        event: dict[str, Any] = {
            "event_id": event_id.strip(),
            "flare_class": flare_class.strip().upper(),
            "start_time": begin_time,
            "source": "NASA DONKI",
        }
        for field, source_field in (
            ("peak_time", "peakTime"),
            ("end_time", "endTime"),
        ):
            parsed = cls._parse_utc(record.get(source_field))
            if parsed is not None:
                event[field] = parsed
        flux = record.get("peakFlux")
        if flux is not None and not isinstance(flux, bool):
            try:
                numeric_flux = float(flux)
            except (TypeError, ValueError):
                numeric_flux = math.nan
            if math.isfinite(numeric_flux) and numeric_flux >= 0:
                event["peak_flux"] = numeric_flux
        link = record.get("link")
        if isinstance(link, str):
            event["source_url"] = link
        return event


nasa_service = NASAService()
