from dataclasses import replace
from datetime import datetime, timezone
from unittest.mock import Mock

import pytest
import requests

from backend.config import settings
from backend.nasa_service import NASAService, NASAServiceError


class FakeResponse:
    def __init__(self, payload, status_code: int = 200, headers=None) -> None:
        self.payload = payload
        self.status_code = status_code
        self.headers = headers or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            error = requests.HTTPError(f"status {self.status_code}")
            error.response = self
            raise error

    def json(self):
        return self.payload


def _service(key: str | None = "test-private-key", response=None):
    session = Mock()
    session.get.return_value = response or FakeResponse([])
    service = NASAService(
        replace(
            settings,
            nasa_api_key=key,
            nasa_donki_base_url="https://ccmc.gsfc.nasa.gov/DONKI-API",
        ),
        session=session,
    )
    return service, session


def test_missing_key_does_not_disable_public_donki_api() -> None:
    service, session = _service(None)

    assert service.get_status()["status"] == "configured"
    assert service.fetch_flare_events() == []

    request = session.get.call_args
    assert request.args == ("https://ccmc.gsfc.nasa.gov/DONKI-API/get/FLR",)
    assert "api_key" not in request.kwargs["params"]
    assert "api_key" not in str(service.get_status()).lower()


def test_fetch_latest_epic_image_metadata() -> None:
    response = FakeResponse(
        [
            {
                "identifier": "20261208003633",
                "caption": "This image was taken by NASA's EPIC camera onboard the NOAA DSCOVR spacecraft",
                "image": "epic_1b_20261208003633",
                "date": "2026-12-08 00:31:45",
            }
        ]
    )
    service, session = _service(response=response)

    image = service.fetch_latest_epic_image()

    assert image["source"] == "NASA DSCOVR EPIC"
    assert image["captured_at"] == "2026-12-08T00:31:45Z"
    assert image["image_url"].endswith("/2026/12/08/png/epic_1b_20261208003633.png")
    assert session.get.call_args.args == ("https://epic.gsfc.nasa.gov/api/natural",)


def test_fetch_normalizes_donki_cme_events() -> None:
    response = FakeResponse(
        [
            {
                "activityID": "2026-01-01T12:00:00-CME-001",
                "startTime": "2026-01-01T12:00Z",
                "speed": 850,
                "halfWidth": 35,
                "latitude": 12,
                "longitude": -20,
                "link": "https://example.nasa.gov/cme",
            }
        ]
    )
    service, session = _service(response=response)

    events = service.fetch_cme_events()

    assert len(events) == 1
    assert events[0]["event_type"] == "CME"
    assert events[0]["speed_km_s"] == 850
    assert events[0]["source"] == "NASA DONKI"
    assert session.get.call_args.args == (
        "https://ccmc.gsfc.nasa.gov/DONKI-API/get/CME",
    )


def test_fetch_uses_new_public_endpoint_and_normalizes_authentic_events() -> None:
    response = FakeResponse(
        [
            {
                "flrID": "2026-01-01T00:00-C1.2",
                "classType": "C1.2",
                "beginTime": "2026-01-01T00:00Z",
                "peakTime": "2026-01-01T00:02Z",
                "endTime": "2026-01-01T00:05Z",
                "peakFlux": "1.2e-6",
                "link": "https://example.nasa.gov/event",
            },
            {"classType": "X1.0"},
            {"flrID": "bad-class", "classType": "unknown", "beginTime": "2026-01-01"},
        ]
    )
    service, session = _service(response=response)

    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    end = datetime(2026, 1, 2, tzinfo=timezone.utc)
    events = service.fetch_flare_events(start_date=start, end_date=end)

    assert len(events) == 1
    assert events[0]["source"] == "NASA DONKI"
    assert events[0]["start_time"] == datetime(2026, 1, 1, tzinfo=timezone.utc)
    assert events[0]["peak_flux"] == pytest.approx(1.2e-6)
    request = session.get.call_args
    assert request.args == ("https://ccmc.gsfc.nasa.gov/DONKI-API/get/FLR",)
    assert request.kwargs["timeout"] > 0
    assert request.kwargs["params"] == {
        "startDate": "2026-01-01",
        "endDate": "2026-01-02",
    }
    assert "api_key" not in request.kwargs["params"]
    assert "test-private-key" not in repr(request)
    assert "test-private-key" not in str(service.get_status())
    assert service.get_status()["status"] == "available"


@pytest.mark.parametrize(
    ("status_code", "code", "status"),
    [
        (401, "access_denied", "access_denied"),
        (403, "access_denied", "access_denied"),
        (404, "endpoint_not_found", "not_found"),
        (429, "rate_limited", "rate_limited"),
    ],
)
def test_http_errors_are_sanitized(
    status_code: int, code: str, status: str
) -> None:
    service, _ = _service(response=FakeResponse({}, status_code, {"Retry-After": "30"}))

    with pytest.raises(NASAServiceError) as error:
        service.fetch_flare_events()

    assert error.value.code == code
    assert service.get_status()["status"] == status
    assert "test-private-key" not in str(error.value)
    if status_code == 429:
        assert error.value.retry_after == "30"


@pytest.mark.parametrize(
    ("exception", "code"),
    [
        (requests.Timeout("secret-url-should-not-leak"), "timeout"),
        (requests.ConnectionError("secret-url-should-not-leak"), "network_error"),
    ],
)
def test_network_errors_keep_nasa_optional(exception, code) -> None:
    service, session = _service()
    session.get.side_effect = exception

    with pytest.raises(NASAServiceError) as error:
        service.fetch_flare_events()

    assert error.value.code == code
    assert "secret-url" not in str(error.value)
    assert service.get_status()["status"] == "unavailable"


def test_cache_prevents_repeated_donki_requests() -> None:
    service, session = _service(response=FakeResponse([]))

    assert service.fetch_flare_events() == []
    assert service.fetch_flare_events() == []

    session.get.assert_called_once()


def test_fetch_rejects_date_ranges_exceeding_upstream_limit() -> None:
    service, session = _service()
    start = datetime(2015, 1, 1, tzinfo=timezone.utc)
    end = datetime(2015, 4, 2, tzinfo=timezone.utc)

    with pytest.raises(NASAServiceError, match="cannot exceed 60 days"):
        service.fetch_flare_events(start_date=start, end_date=end)

    session.get.assert_not_called()
