"""Copy MongoDB observations and events into Supabase without deleting source data."""

import json
from collections import Counter
from typing import Any

from pymongo import MongoClient
from pymongo.errors import PyMongoError

from backend.config import settings
from backend.database import DatabaseError, database


def migrate() -> dict[str, Any]:
    result: dict[str, Any] = {
        "status": "unavailable",
        "observations": {"scanned": 0, "migrated": 0, "skipped": 0, "failed": 0},
        "events": {"scanned": 0, "migrated": 0, "skipped": 0, "failed": 0},
    }
    if not settings.supabase_db_url:
        result["reason"] = "SUPABASE_DB_URL is not configured."
        return result

    client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=5000)
    try:
        client.admin.command("ping")
        source = client[settings.mongodb_database]
        database.connect()
        for collection_name, importer in (
            ("solar_observations", database.import_observation),
            ("solar_events", database.import_event),
        ):
            stats: Counter[str] = Counter()
            for record in source[collection_name].find({}).batch_size(500):
                stats["scanned"] += 1
                try:
                    was_inserted = importer(dict(record))
                except (DatabaseError, TypeError, ValueError):
                    stats["failed"] += 1
                else:
                    stats["migrated" if was_inserted else "skipped"] += 1
            result[collection_name.removeprefix("solar_")] = {
                name: stats[name]
                for name in ("scanned", "migrated", "skipped", "failed")
            }
        result["status"] = "completed"
        return result
    except PyMongoError:
        result["reason"] = "Could not read the configured MongoDB database."
        return result
    except DatabaseError as exc:
        result["reason"] = str(exc)
        return result
    finally:
        client.close()


def main() -> int:
    result = migrate()
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
