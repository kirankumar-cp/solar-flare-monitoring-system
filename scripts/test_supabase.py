"""Verify Supabase tables and an isolated observation CRUD lifecycle."""

import json
import uuid
from datetime import datetime, timezone
from urllib.error import URLError
from urllib.request import urlopen

from backend.config import settings
from backend.database import DatabaseError, database


def run() -> dict[str, object]:
    if not settings.supabase_db_url:
        return {"status": "failed", "reason": "SUPABASE_DB_URL is not configured."}

    source = f"SUPABASE_TEST:{uuid.uuid4()}"
    observed_at = datetime.now(timezone.utc)
    satellite = 9999
    observation = {
        "time_tag": observed_at.isoformat(),
        "satellite": satellite,
        "flux": 1.23e-8,
        "observed_flux": 1.23e-8,
        "energy": "0.1-0.8nm",
        "source": source,
    }
    checks: dict[str, object] = {"connection": False}
    error: str | None = None
    try:
        database.connect()
        checks["connection"] = True
        tables = database.table_names()
        required = {
            "solar_observations",
            "solar_events",
            "solar_forecasts",
            "system_logs",
        }
        checks["tables"] = sorted(tables)
        if not required.issubset(tables):
            raise DatabaseError("One or more required Supabase tables are missing.")

        database.save_observation(observation)
        checks["inserted"] = True
        checks["insert"] = True
        rows = database.get_observations(
            start_time=observed_at, end_time=observed_at, limit=10
        )
        found = next((row for row in rows if row.get("source") == source), None)
        if found is None:
            raise DatabaseError("The test observation could not be read back.")
        checks["read"] = True

        observation["flux"] = 2.34e-8
        database.save_observation(observation)
        updated = database.get_observations(
            start_time=observed_at, end_time=observed_at, limit=10
        )
        found = next((row for row in updated if row.get("source") == source), None)
        if found is None or found["flux"] != observation["flux"]:
            raise DatabaseError("The test observation update was not confirmed.")
        checks["update"] = True

        status_url = f"http://{settings.api_host}:{settings.api_port}/api/database/status"
        with urlopen(status_url, timeout=5) as response:
            health = json.loads(response.read().decode("utf-8"))
        if response.status != 200 or health.get("connected") is not True:
            raise DatabaseError("The database health endpoint did not report connected.")
        checks["health_endpoint"] = True
    except (DatabaseError, URLError, OSError, ValueError) as exc:
        error = str(exc)
    finally:
        if checks.get("inserted") is True:
            try:
                checks["delete"] = database.delete_test_observation(
                    observed_at=observed_at,
                    satellite=satellite,
                    source=source,
                )
            except DatabaseError:
                checks["delete"] = False
    passed = error is None and checks.get("delete") is True
    result: dict[str, object] = {"status": "passed" if passed else "failed", **checks}
    if error is not None:
        result["reason"] = error
    elif not passed:
        result["reason"] = "The dedicated test observation was not deleted."
    return result


def main() -> int:
    result = run()
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
