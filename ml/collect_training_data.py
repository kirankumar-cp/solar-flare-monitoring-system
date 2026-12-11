"""Collect recent authentic NOAA observations and NASA events into Supabase."""

import argparse
import json
from datetime import datetime, timedelta, timezone
from typing import Any

from backend import database as database_module
from backend.database import DatabaseError
from backend.nasa_service import NASAServiceError, nasa_service
from backend.noaa_service import NOAAServiceError, noaa_service
from ml.features import parse_utc_datetime

MAX_COLLECTION_DAYS = 7


def collect_training_data(
    *,
    days: int = MAX_COLLECTION_DAYS,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Fetch and persist real records from the supported NOAA/NASA services."""
    if (
        isinstance(days, bool)
        or not isinstance(days, int)
        or not 1 <= days <= MAX_COLLECTION_DAYS
    ):
        raise ValueError(f"days must be an integer from 1 to {MAX_COLLECTION_DAYS}.")
    if not nasa_service.configured:
        raise NASAServiceError(
            "not_configured",
            "Configure NASA_DONKI_BASE_URL in the root .env before collecting labeled training data.",
        )

    end = now or datetime.now(timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    end = end.astimezone(timezone.utc)
    start = end - timedelta(days=days)

    observations = [
        observation
        for observation in noaa_service.fetch_historical_observations()
        if (
            (observed_at := parse_utc_datetime(observation.get("time_tag")))
            is not None
            and start <= observed_at <= end
        )
    ]
    if not observations:
        raise NOAAServiceError(
            "empty_history",
            "NOAA returned no observations in the requested collection interval.",
        )

    events = [
        event
        for event in nasa_service.fetch_flare_events(start_date=start, end_date=end)
        if (
            (event_start := parse_utc_datetime(event.get("start_time"))) is not None
            and start <= event_start <= end
        )
    ]

    database_module.database.connect()
    for observation in observations:
        database_module.database.save_observation(observation)
    for event in events:
        database_module.database.save_event(event)

    return {
        "status": "collected",
        "collection_start": start.isoformat(),
        "collection_end": end.isoformat(),
        "observations_saved": len(observations),
        "flare_events_saved": len(events),
        "warning": (
            "Collected records do not prove complete event-catalog coverage. "
            "Verify coverage before using this interval to train."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Save up to seven days of authentic NOAA observations and NASA "
            "DONKI flare events to Supabase PostgreSQL."
        )
    )
    parser.add_argument(
        "--days",
        type=int,
        choices=range(1, MAX_COLLECTION_DAYS + 1),
        default=MAX_COLLECTION_DAYS,
        help="Rolling collection period (1-7 days; default: 7).",
    )
    args = parser.parse_args()
    try:
        result = collect_training_data(days=args.days)
    except (ValueError, NOAAServiceError, NASAServiceError, DatabaseError) as exc:
        print(json.dumps({"status": "unavailable", "reason": str(exc)}, indent=2))
        return 1

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
