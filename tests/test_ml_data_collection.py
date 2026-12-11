from datetime import datetime, timedelta, timezone
from unittest.mock import Mock

import pytest

from backend.nasa_service import NASAServiceError
from ml.import_noaa_history import _date_windows
from ml import collect_training_data as collector


START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def test_historical_event_query_windows_cover_interval_without_oversized_requests() -> None:
    end = START + timedelta(days=190)
    windows = list(_date_windows(START, end))

    assert windows[0][0] == START
    assert windows[-1][1] == end
    assert all(
        window_end - window_start <= timedelta(days=60)
        for window_start, window_end in windows
    )
    assert all(
        following[0] == previous[1] + timedelta(days=1)
        for previous, following in zip(windows, windows[1:])
    )


def _observation(time: datetime) -> dict[str, object]:
    return {
        "time_tag": time.isoformat().replace("+00:00", "Z"),
        "flux": 1e-7,
        "energy": "0.1-0.8nm",
    }


def test_collect_saves_only_observations_in_window_and_official_events(monkeypatch) -> None:
    observations = [
        _observation(START - timedelta(minutes=1)),
        _observation(START),
        _observation(START + timedelta(days=1)),
    ]
    event = {
        "source": "NASA DONKI",
        "event_id": "official-event",
        "start_time": START + timedelta(hours=12),
    }
    outside_event = {
        "source": "NASA DONKI",
        "event_id": "outside-event",
        "start_time": START - timedelta(minutes=1),
    }
    noaa = Mock(fetch_historical_observations=Mock(return_value=observations))
    nasa = Mock(configured=True, fetch_flare_events=Mock(return_value=[event, outside_event]))
    database = Mock()
    monkeypatch.setattr(collector, "noaa_service", noaa)
    monkeypatch.setattr(collector, "nasa_service", nasa)
    monkeypatch.setattr(collector.database_module, "database", database)

    result = collector.collect_training_data(days=1, now=START + timedelta(days=1))

    assert result["observations_saved"] == 2
    assert result["flare_events_saved"] == 1
    assert "do not prove complete event-catalog coverage" in result["warning"]
    database.connect.assert_called_once()
    assert database.save_observation.call_count == 2
    database.save_event.assert_called_once_with(event)
    assert nasa.fetch_flare_events.call_args.kwargs == {
        "start_date": START,
        "end_date": START + timedelta(days=1),
    }


def test_collect_requires_donki_endpoint_before_fetching_observations(monkeypatch) -> None:
    noaa = Mock()
    monkeypatch.setattr(collector, "noaa_service", noaa)
    monkeypatch.setattr(
        collector, "nasa_service", Mock(configured=False)
    )

    with pytest.raises(NASAServiceError, match="NASA_DONKI_BASE_URL"):
        collector.collect_training_data()

    noaa.fetch_historical_observations.assert_not_called()


@pytest.mark.parametrize("days", [0, 8, True, 1.5])
def test_collect_rejects_invalid_day_count(days, monkeypatch) -> None:
    monkeypatch.setattr(collector, "nasa_service", Mock(configured=True))

    with pytest.raises(ValueError, match="days must be an integer"):
        collector.collect_training_data(days=days)
