from dataclasses import replace
from datetime import datetime, timezone
from unittest.mock import MagicMock

import psycopg
import pytest

from backend import database as database_module
from backend.config import settings
from backend.database import DatabaseError, SolarFlareDatabase


class FakeCursor:
    def __init__(self, state) -> None:
        self.state = state

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        return None

    def execute(self, query, parameters=None) -> None:
        self.state["queries"].append((query, parameters))
        self.state["last_query"] = query

    def fetchone(self):
        if self.state.get("last_query") == "SELECT 1":
            return {"ok": 1}
        if self.state["one"]:
            return self.state["one"].pop(0)
        return None

    def fetchall(self):
        return self.state["all"].pop(0) if self.state["all"] else []


class FakeConnection:
    def __init__(self, state) -> None:
        self.state = state

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        return None

    def cursor(self):
        return FakeCursor(self.state)

    def commit(self) -> None:
        self.state["commits"] += 1

    def transaction(self):
        self.state["transactions"] += 1
        return FakeTransaction()


class FakeTransaction:
    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        return None


@pytest.fixture
def db(monkeypatch: pytest.MonkeyPatch):
    state = {
        "queries": [],
        "one": [],
        "all": [],
        "last_query": "",
        "connect_calls": 0,
        "connect_kwargs": [],
        "commits": 0,
        "transactions": 0,
    }
    config = replace(settings, supabase_db_url="postgresql://safe-test-only")
    database = SolarFlareDatabase(config)

    def fake_connect(*_args, **_kwargs):
        state["connect_calls"] += 1
        state["connect_kwargs"].append(_kwargs)
        return FakeConnection(state)

    monkeypatch.setattr(database_module.psycopg, "connect", fake_connect)
    return database, state


def test_connection_status_reports_success_and_creates_required_tables(db) -> None:
    database, state = db

    assert database.connection_status() == {
        "connected": True,
        "database": "Supabase PostgreSQL",
    }
    statements = [query for query, _ in state["queries"]]
    for table in (
        "solar_observations",
        "solar_events",
        "solar_forecasts",
        "system_logs",
    ):
        assert any(f"CREATE TABLE IF NOT EXISTS {table}" in query for query in statements)
    assert state["connect_kwargs"][0]["connect_timeout"] == 5
    assert state["connect_kwargs"][0]["sslmode"] == "require"


def test_connection_status_sanitizes_postgresql_errors(db, monkeypatch, caplog) -> None:
    database, _ = db

    def fail(*_args, **_kwargs):
        raise psycopg.OperationalError("postgresql://user:private-password@host")

    monkeypatch.setattr(database_module.psycopg, "connect", fail)
    status = database.connection_status()

    assert status["connected"] is False
    assert "private-password" not in repr(status)
    assert "SUPABASE_DB_URL" not in repr(status)
    assert "private-password" not in caplog.text


def test_query_failure_logs_operation_statement_and_sanitized_traceback(
    db, monkeypatch, caplog
) -> None:
    database, _ = db
    original_execute = FakeCursor.execute

    def fail_observation_insert(self, query, parameters=None):
        if "INSERT INTO solar_observations" in query:
            raise psycopg.ProgrammingError(
                "query failed: postgresql://user:private-password@db.example/test "
                "password=private-password api_key=private-api-key"
            )
        return original_execute(self, query, parameters)

    monkeypatch.setattr(FakeCursor, "execute", fail_observation_insert)
    observation = {
        "time_tag": "2026-01-01T00:00:00Z",
        "satellite": 18,
        "flux": 1e-6,
        "energy": "0.1-0.8nm",
    }

    with caplog.at_level("ERROR", logger="backend.database"):
        with pytest.raises(DatabaseError):
            database.save_observation(observation)

    assert "operation=upsert_observation" in caplog.text
    assert "exception_class=ProgrammingError" in caplog.text
    assert "sqlstate=unavailable" in caplog.text
    assert "INSERT INTO solar_observations" in caplog.text
    assert "traceback=" in caplog.text
    assert "[REDACTED_URL]" in caplog.text
    assert "password=[REDACTED]" in caplog.text
    assert "api_key=[REDACTED]" in caplog.text
    assert "private-password" not in caplog.text
    assert "private-api-key" not in caplog.text


def test_connection_status_requires_database_url() -> None:
    database = SolarFlareDatabase(replace(settings, supabase_db_url=None))

    status = database.connection_status()

    assert status == {
        "connected": False,
        "database": "Supabase PostgreSQL",
        "error": "SUPABASE_DB_URL is not configured.",
    }


def test_save_observation_uses_utc_parameterized_upsert(db) -> None:
    database, state = db
    state["one"].append({"id": 7})
    observation = {
        "time_tag": "2026-01-01T01:00:00+01:00",
        "satellite": 18,
        "flux": 1e-6,
        "observed_flux": 1e-6,
        "energy": "0.1-0.8nm",
        "source": "NOAA SWPC",
    }

    assert database.save_observation(observation) is True

    insert_query, parameters = next(
        (query, params)
        for query, params in state["queries"]
        if "INSERT INTO solar_observations" in query
    )
    assert "ON CONFLICT" in insert_query
    assert parameters[0] == datetime(2026, 1, 1, tzinfo=timezone.utc)
    assert parameters[1] == 18
    assert parameters[5] == "NOAA SWPC"
    assert "VALUES (%s" in insert_query


@pytest.mark.parametrize(
    "observation",
    [
        {"time_tag": "2026-01-01T00:00:00Z", "flux": None, "energy": "0.1-0.8nm"},
        {"time_tag": "2026-01-01T00:00:00Z", "flux": float("nan"), "energy": "0.1-0.8nm"},
        {"time_tag": "2026-01-01T00:00:00Z", "flux": -1, "energy": "0.1-0.8nm"},
        {"time_tag": "bad", "flux": 1e-6, "energy": "0.1-0.8nm"},
        {"time_tag": "2026-01-01T00:00:00Z", "flux": 1e-6, "energy": "other"},
    ],
)
def test_invalid_observation_is_not_written(db, observation) -> None:
    database, state = db

    with pytest.raises(DatabaseError):
        database.save_observation(observation)

    assert not any("INSERT INTO solar_observations" in query for query, _ in state["queries"])


def test_observation_rejects_unconfirmed_database_write(db) -> None:
    database, state = db
    state["one"].append(None)
    observation = {
        "time_tag": "2026-01-01T00:00:00Z",
        "satellite": 18,
        "flux": 1e-6,
        "energy": "0.1-0.8nm",
    }

    assert database.import_observation(observation) is False
    assert any("UPDATE solar_observations" in query for query, _ in state["queries"])


def test_import_observation_batch_uses_one_connection_and_deduplicates(db) -> None:
    database, state = db
    state["all"].append([{"inserted": True}])
    observation = {
        "time_tag": "2026-01-01T00:00:00Z",
        "satellite": 18,
        "flux": 1e-6,
        "energy": "0.1-0.8nm",
        "source": "NOAA NCEI GOES Science Quality",
        "quality_flag": 0,
    }

    result = database.import_observation_batch([observation, observation])

    assert result == {"inserted": 1, "duplicates": 1}
    assert state["connect_calls"] == 1
    insert_query = next(
        query for query, _ in state["queries"] if "INSERT INTO solar_observations" in query
    )
    assert "jsonb_to_recordset" in insert_query
    assert "ON CONFLICT" in insert_query
    assert "DO UPDATE" in insert_query
    assert "RETURNING (xmax = 0) AS inserted" in insert_query
    assert state["transactions"] == 1


def test_import_observation_batches_reuses_connection_and_commits_each_batch(db) -> None:
    database, state = db
    state["all"].extend([[{"inserted": True}], [{"inserted": False}]])
    observation = {
        "time_tag": "2026-01-01T00:00:00Z",
        "satellite": 18,
        "flux": 1e-6,
        "energy": "0.1-0.8nm",
    }

    results = database.import_observation_batches([[observation], [observation]])

    assert results == [
        {"batch": 1, "inserted": 1, "duplicates": 0, "failed": 0, "error": None},
        {"batch": 2, "inserted": 0, "duplicates": 1, "failed": 0, "error": None},
    ]
    assert state["connect_calls"] == 1
    assert state["transactions"] == 2


def test_import_observation_batch_rejects_oversized_batch_before_connecting(db) -> None:
    database, state = db
    observation = {
        "time_tag": "2026-01-01T00:00:00Z",
        "satellite": 18,
        "flux": 1e-6,
        "energy": "0.1-0.8nm",
    }

    with pytest.raises(ValueError, match="cannot exceed"):
        database.import_observation_batch([observation] * 2001)

    assert state["connect_calls"] == 0


def test_get_observations_preserves_range_and_ascending_order(db) -> None:
    database, state = db
    newest = {"observed_at": datetime(2026, 1, 2, tzinfo=timezone.utc)}
    oldest = {"observed_at": datetime(2026, 1, 1, tzinfo=timezone.utc)}
    state["all"].append([newest, oldest])

    result = database.get_observations(
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc), limit=5
    )

    assert result == [oldest, newest]
    query, parameters = next(
        (query, params)
        for query, params in state["queries"]
        if "FROM solar_observations" in query
    )
    assert "observed_at >= %s" in query
    assert parameters == [datetime(2026, 1, 1, tzinfo=timezone.utc), 5]


def test_get_observations_rejects_non_positive_limit(db) -> None:
    database, _ = db

    with pytest.raises(ValueError, match="positive integer"):
        database.get_observations(limit=0)


def test_save_event_upserts_by_preserved_source_identifier(db) -> None:
    database, state = db

    assert database.save_event(
        {
            "event_id": "NASA-FLR-1",
            "source": "NASA DONKI",
            "start_time": "2026-01-01T00:00:00Z",
            "flare_class": "C1.0",
        }
    )

    query, parameters = next(
        (query, params)
        for query, params in state["queries"]
        if "INSERT INTO solar_events" in query
    )
    assert "ON CONFLICT (dedupe_key) DO NOTHING" in query
    assert parameters[1] == "NASA-FLR-1"
    assert parameters[2] == datetime(2026, 1, 1, tzinfo=timezone.utc)
