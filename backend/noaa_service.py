"""Fetch and validate real-time NOAA SWPC GOES X-ray data."""

import math
from datetime import datetime, timezone
from typing import Any

import requests

from backend.config import Settings, settings

ENERGY_CHANNEL = "0.1-0.8nm"
REQUEST_TIMEOUT_SECONDS = 12


class NOAAServiceError(RuntimeError):
    """Raised when a NOAA response cannot be fetched or validated."""


class NOAAService:
    """Small client for NOAA's public GOES X-ray and probability feeds."""

    def __init__(
        self,
        config: Settings = settings,
        session: requests.Session | None = None,
    ) -> None:
        self.config = config
        self.session = session or requests.Session()

    def _get_json(self, url: str) -> Any:
        try:
            response = self.session.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
            response.raise_for_status()
        except requests.Timeout as exc:
            raise NOAAServiceError(
                "NOAA request timed out; live data is temporarily unavailable."
            ) from exc
        except requests.ConnectionError as exc:
            raise NOAAServiceError(
                "Could not connect to NOAA; live data is temporarily unavailable."
            ) from exc
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            raise NOAAServiceError(
                f"NOAA returned an HTTP error (status {status})."
            ) from exc
        except requests.RequestException as exc:
            raise NOAAServiceError(
                "NOAA request failed; live data is temporarily unavailable."
            ) from exc

        try:
            return response.json()
        except (requests.exceptions.JSONDecodeError, ValueError) as exc:
            raise NOAAServiceError("NOAA returned invalid JSON.") from exc

    @staticmethod
    def _parse_timestamp(value: Any) -> datetime | None:
        if not isinstance(value, str) or not value.strip():
            return None
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    @staticmethod
    def _optional_number(value: Any) -> float | None:
        if value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    @classmethod
    def _normalize_xray_record(cls, record: Any) -> dict[str, Any] | None:
        if not isinstance(record, dict) or record.get("energy") != ENERGY_CHANNEL:
            return None

        timestamp = cls._parse_timestamp(record.get("time_tag"))
        flux = cls._optional_number(record.get("flux"))
        if timestamp is None or flux is None or flux < 0:
            return None

        satellite = cls._optional_number(record.get("satellite"))
        normalized: dict[str, Any] = {
            "time_tag": timestamp.isoformat().replace("+00:00", "Z"),
            "satellite": int(satellite) if satellite is not None and satellite.is_integer() else None,
            "flux": flux,
            "observed_flux": cls._optional_number(record.get("observed_flux")),
            "energy": ENERGY_CHANNEL,
            "source": "NOAA SWPC",
        }

        if "electron_correction" in record:
            normalized["electron_correction"] = cls._optional_number(
                record.get("electron_correction")
            )
        return normalized

    def _fetch_xray_observations(self, url: str, data_kind: str) -> list[dict[str, Any]]:
        payload = self._get_json(url)
        if not isinstance(payload, list):
            raise NOAAServiceError(
                f"NOAA returned an unexpected {data_kind} response; expected a JSON list."
            )

        observations = [
            observation
            for record in payload
            if (observation := self._normalize_xray_record(record)) is not None
        ]
        if not observations:
            raise NOAAServiceError(
                f"NOAA returned no valid {ENERGY_CHANNEL} {data_kind} observations."
            )
        observations.sort(key=lambda item: item["time_tag"])
        return observations

    def fetch_latest_observation(self) -> dict[str, Any]:
        """Return the newest valid observation from the live one-day feed."""
        observations = self.fetch_recent_observations()
        return observations[-1]

    def fetch_recent_observations(self) -> list[dict[str, Any]]:
        """Return the authentic observations from NOAA's live one-day feed."""
        return self._fetch_xray_observations(self.config.noaa_xray_live_url, "live")

    def fetch_historical_observations(self) -> list[dict[str, Any]]:
        """Return valid GOES 0.1-0.8nm records from NOAA's seven-day feed."""
        return self._fetch_xray_observations(
            self.config.noaa_xray_history_url, "historical"
        )

    def fetch_probability_forecast(self) -> list[dict[str, Any]]:
        """Return official NOAA solar probability forecast records."""
        payload = self._get_json(self.config.noaa_probability_url)
        if isinstance(payload, dict):
            payload = [payload]
        if not isinstance(payload, list):
            raise NOAAServiceError(
                "NOAA returned an unexpected probability forecast response."
            )

        forecasts = [record for record in payload if isinstance(record, dict)]
        if not forecasts:
            raise NOAAServiceError("NOAA returned an empty probability forecast.")
        return forecasts

    @staticmethod
    def _normalize_rtsw_timestamp(value: Any) -> str | None:
        timestamp = NOAAService._parse_timestamp(value)
        return timestamp.isoformat().replace("+00:00", "Z") if timestamp else None

    def fetch_recent_solar_wind(self) -> list[dict[str, Any]]:
        """Return normalized one-minute Real-Time Solar Wind plasma records."""
        payload = self._get_json(self.config.noaa_rtsw_wind_url)
        if not isinstance(payload, list):
            raise NOAAServiceError(
                "NOAA returned an unexpected Real-Time Solar Wind response."
            )

        records: list[dict[str, Any]] = []
        for record in payload:
            if not isinstance(record, dict):
                continue
            time_tag = self._normalize_rtsw_timestamp(record.get("time_tag"))
            speed = self._optional_number(record.get("proton_speed"))
            density = self._optional_number(record.get("proton_density"))
            source = record.get("source")
            if time_tag is None or not isinstance(source, str) or not source.strip():
                continue
            if speed is not None and speed < 0:
                speed = None
            if density is not None and density < 0:
                density = None
            if speed is None and density is None:
                continue
            records.append(
                {
                    "time_tag": time_tag,
                    "source": source.strip(),
                    "active": record.get("active") is True,
                    "speed_km_s": speed,
                    "density_cm3": density,
                    "overall_quality": self._optional_number(
                        record.get("overall_quality")
                    ),
                }
            )
        if not records:
            raise NOAAServiceError(
                "NOAA returned no valid Real-Time Solar Wind plasma observations."
            )
        records.sort(key=lambda item: item["time_tag"])
        return records

    def fetch_recent_magnetic_field(self) -> list[dict[str, Any]]:
        """Return normalized one-minute Real-Time Solar Wind magnetic-field records."""
        payload = self._get_json(self.config.noaa_rtsw_mag_url)
        if not isinstance(payload, list):
            raise NOAAServiceError(
                "NOAA returned an unexpected magnetic-field response."
            )

        records: list[dict[str, Any]] = []
        for record in payload:
            if not isinstance(record, dict):
                continue
            time_tag = self._normalize_rtsw_timestamp(record.get("time_tag"))
            bt = self._optional_number(record.get("bt"))
            bz_gsm = self._optional_number(record.get("bz_gsm"))
            bz_gse = self._optional_number(record.get("bz_gse"))
            source = record.get("source")
            if time_tag is None or not isinstance(source, str) or not source.strip():
                continue
            if bt is None and bz_gsm is None and bz_gse is None:
                continue
            records.append(
                {
                    "time_tag": time_tag,
                    "source": source.strip(),
                    "active": record.get("active") is True,
                    "bt_nT": bt,
                    "bz_gsm_nT": bz_gsm,
                    "bz_gse_nT": bz_gse,
                    "overall_quality": self._optional_number(
                        record.get("overall_quality")
                    ),
                }
            )
        if not records:
            raise NOAAServiceError(
                "NOAA returned no valid Real-Time Solar Wind magnetic-field observations."
            )
        records.sort(key=lambda item: item["time_tag"])
        return records


noaa_service = NOAAService()
