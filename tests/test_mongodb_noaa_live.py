"""Read-only diagnostic for the MongoDB source retained for one-way migration.

Run from the solar-flare-monitor directory:
    python -m tests.test_mongodb_noaa_live
"""

from pymongo import MongoClient
from pymongo.errors import PyMongoError

from backend.config import settings


def main() -> None:
    client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=5000)
    try:
        client.admin.command("ping")
    except PyMongoError as exc:
        print("MongoDB source database is unavailable; no records were changed.")
        raise SystemExit(1) from exc
    finally:
        client.close()
    print("MongoDB source database is reachable. No records were changed.")


if __name__ == "__main__":
    main()
