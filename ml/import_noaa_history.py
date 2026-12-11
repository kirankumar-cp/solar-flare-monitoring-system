"""Import NOAA NCEI science-quality GOES XRS NetCDF archives and DONKI events."""

import argparse
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
from netCDF4 import Dataset, num2date

from backend import database as database_module
from backend.database import DatabaseError, OBSERVATION_IMPORT_BATCH_SIZE
from backend.nasa_service import (
    MAX_EVENT_QUERY_DAYS,
    NASAServiceError,
    nasa_service,
)
from ml.features import parse_utc_datetime

ARCHIVE_URL = (
    "https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/"
    "science/xrs/"
)
SOURCE = "NOAA NCEI GOES Science Quality"
SATELLITE_PATTERN = re.compile(r"_g(\d+)_", re.IGNORECASE)


class HistoricalImportError(ValueError):
    """Raised when an NCEI file cannot be interpreted as XRS science data."""


def _satellite_number(path: Path) -> int:
    match = SATELLITE_PATTERN.search(path.name)
    if match is None:
        raise HistoricalImportError(
            f"Cannot determine the GOES identifier from {path.name}."
        )
    return int(match.group(1))


def read_ncei_file(
    path: Path, *, start: datetime, end: datetime
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Read the long-channel (0.1-0.8 nm) data, omitting missing/flagged rows."""
    counts = {"missing": 0, "quality_flagged": 0, "outside_interval": 0}
    try:
        with Dataset(path, mode="r") as dataset:
            time_variable = dataset.variables["time"]
            flux_variable = dataset.variables["xrsb_flux"]
            flag_variable = dataset.variables["xrsb_flag"]
            times = num2date(
                time_variable[:],
                units=time_variable.units,
                calendar=getattr(time_variable, "calendar", "standard"),
                only_use_cftime_datetimes=False,
                only_use_python_datetimes=True,
            )
            fluxes = flux_variable[:]
            flags = flag_variable[:]
    except (OSError, KeyError, AttributeError, TypeError, ValueError) as exc:
        raise HistoricalImportError(
            f"{path.name} is not a readable NCEI XRS science-quality NetCDF file."
        ) from exc

    satellite = _satellite_number(path)
    observations: list[dict[str, Any]] = []
    if len(times) != len(fluxes) or len(times) != len(flags):
        raise HistoricalImportError(f"{path.name} has inconsistent record lengths.")

    for timestamp_value, flux_value, flag_value in zip(times, fluxes, flags):
        if (
            np.ma.is_masked(timestamp_value)
            or np.ma.is_masked(flux_value)
            or np.ma.is_masked(flag_value)
        ):
            counts["missing"] += 1
            continue
        try:
            timestamp = timestamp_value.replace(tzinfo=timezone.utc)
            flux = float(flux_value)
            quality_flag = int(flag_value)
        except (AttributeError, TypeError, ValueError, OverflowError):
            counts["missing"] += 1
            continue
        if not np.isfinite(flux) or flux < 0:
            counts["missing"] += 1
            continue
        if quality_flag != 0:
            counts["quality_flagged"] += 1
            continue
        if not start <= timestamp <= end:
            counts["outside_interval"] += 1
            continue
        observations.append(
            {
                "observed_at": timestamp,
                "time_tag": timestamp.isoformat().replace("+00:00", "Z"),
                "satellite": satellite,
                "flux": flux,
                "observed_flux": None,
                "energy": "0.1-0.8nm",
                "source": SOURCE,
                "quality_flag": quality_flag,
            }
        )
    return observations, counts


def observation_coverage_gaps(
    timestamps: list[datetime], *, expected_minutes: int = 1
) -> list[dict[str, str]]:
    """Report uncovered intervals larger than the expected sample cadence."""
    ordered = sorted(set(timestamps))
    expected_gap = timedelta(minutes=expected_minutes)
    gaps = []
    for previous, current in zip(ordered, ordered[1:]):
        if current - previous > expected_gap:
            gaps.append(
                {
                    "from": previous.isoformat(),
                    "to": current.isoformat(),
                    "missing_minutes": str(
                        max(0, int((current - previous).total_seconds() // 60) - 1)
                    ),
                }
            )
    return gaps


def event_catalog_coverage_gaps(
    start: datetime, end: datetime, manifest_path: Path | None
) -> list[dict[str, str]]:
    """Return all intervals not explicitly verified as catalog-complete."""
    if manifest_path is None:
        return [{"from": start.isoformat(), "to": end.isoformat()}]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        covered_start = parse_utc_datetime(manifest.get("coverage_start"))
        covered_end = parse_utc_datetime(manifest.get("coverage_end"))
        valid = (
            manifest.get("coverage_complete") is True
            and manifest.get("source") in {"NASA DONKI", "NOAA SWPC"}
            and isinstance(manifest.get("verification_note"), str)
            and bool(manifest["verification_note"].strip())
            and covered_start is not None
            and covered_end is not None
            and covered_start < covered_end
        )
    except (OSError, AttributeError, TypeError, ValueError, json.JSONDecodeError):
        valid = False
        covered_start = covered_end = None
    if not valid or covered_start is None or covered_end is None:
        return [{"from": start.isoformat(), "to": end.isoformat()}]

    gaps = []
    if start < covered_start:
        gaps.append({"from": start.isoformat(), "to": min(end, covered_start).isoformat()})
    if covered_end < end:
        gaps.append({"from": max(start, covered_end).isoformat(), "to": end.isoformat()})
    if covered_end < start or covered_start > end:
        return [{"from": start.isoformat(), "to": end.isoformat()}]
    return [gap for gap in gaps if gap["from"] < gap["to"]]


def _date_windows(start: datetime, end: datetime):
    cursor = start
    while cursor <= end:
        window_end = min(end, cursor + timedelta(days=MAX_EVENT_QUERY_DAYS))
        yield cursor, window_end
        cursor = window_end + timedelta(days=1)


def import_history(
    *,
    archive_path: Path,
    start: datetime,
    end: datetime,
    event_coverage_manifest: Path | None = None,
) -> dict[str, Any]:
    """Import available official files and DONKI events without asserting completeness."""
    start = parse_utc_datetime(start)
    end = parse_utc_datetime(end)
    if start is None or end is None or start >= end:
        raise ValueError("A valid increasing UTC start/end interval is required.")
    if not archive_path.exists():
        raise HistoricalImportError(
            f"Archive path {archive_path} does not exist. Download the NCEI daily "
            "sci_xrsf-l2-avg1m_gNN_dYYYYMMDD_v*.nc files into that directory."
        )
    files = [archive_path] if archive_path.is_file() else sorted(archive_path.rglob("*.nc"))
    files = [path for path in files if path.suffix.lower() == ".nc"]
    if not files:
        raise HistoricalImportError(
            f"No NetCDF files found in {archive_path}. Download official NCEI daily "
            "XRS science-quality files named sci_xrsf-l2-avg1m_gNN_dYYYYMMDD_v*.nc."
        )

    observations: dict[tuple[datetime, int], dict[str, Any]] = {}
    rejected_files: list[str] = []
    skipped = {"missing": 0, "quality_flagged": 0, "outside_interval": 0}
    for path in files:
        try:
            records, file_counts = read_ncei_file(path, start=start, end=end)
        except HistoricalImportError:
            rejected_files.append(path.name)
            continue
        for key in skipped:
            skipped[key] += file_counts[key]
        for observation in records:
            identity = (observation["observed_at"], observation["satellite"])
            observations[identity] = observation

    if not observations:
        raise HistoricalImportError(
            "No valid, quality-flag-zero 0.1-0.8 nm records were found in the "
            "selected interval. Verify the archive files and requested dates."
        )

    inserted = duplicate = failed = 0
    ordered_observations = list(observations.values())
    batches = [
        ordered_observations[offset : offset + OBSERVATION_IMPORT_BATCH_SIZE]
        for offset in range(0, len(ordered_observations), OBSERVATION_IMPORT_BATCH_SIZE)
    ]
    batch_results = database_module.database.import_observation_batches(batches)
    failed_batches = []
    for batch_number, batch_result in enumerate(batch_results, start=1):
        inserted += batch_result["inserted"]
        duplicate += batch_result["duplicates"]
        failed += batch_result["failed"]
        if batch_result["failed"]:
            batch = batches[batch_number - 1]
            failed_batches.append(
                {
                    "batch": batch_number,
                    "records": batch_result["failed"],
                    "first_timestamp": batch[0]["observed_at"].isoformat(),
                    "last_timestamp": batch[-1]["observed_at"].isoformat(),
                    "error": batch_result["error"],
                }
            )

    event_count = 0
    event_status = "unavailable"
    event_error: str | None = None
    try:
        for window_start, window_end in _date_windows(start, end):
            for event in nasa_service.fetch_flare_events(
                start_date=window_start, end_date=window_end
            ):
                database_module.database.import_event(event)
                event_count += 1
        event_status = "fetched"
    except (NASAServiceError, DatabaseError) as exc:
        event_error = str(exc)

    timestamps = [timestamp for timestamp, _ in observations]
    return {
        "status": "completed" if failed == 0 else "partial",
        "source": SOURCE,
        "archive_url": ARCHIVE_URL,
        "interval_start": start.isoformat(),
        "interval_end": end.isoformat(),
        "observation_files_found": len(files),
        "observation_files_rejected": rejected_files,
        "observations_read": len(observations),
        "observations_migrated": inserted,
        "observations_already_present": duplicate,
        "observations_failed": failed,
        "observation_import_batch_size": OBSERVATION_IMPORT_BATCH_SIZE,
        "observation_import_batches": len(batches),
        "observation_import_failed_batches": failed_batches,
        "skipped_missing": skipped["missing"],
        "skipped_quality_flagged": skipped["quality_flagged"],
        "skipped_outside_interval": skipped["outside_interval"],
        "observation_coverage_gap_count": len(
            observation_coverage_gaps(timestamps)
        ),
        "observation_coverage_gaps": observation_coverage_gaps(timestamps),
        "event_source": "NASA DONKI",
        "events_fetched": event_count,
        "event_import_status": event_status,
        "event_import_error": event_error,
        "event_catalog_coverage_gaps": event_catalog_coverage_gaps(
            start, end, event_coverage_manifest
        ),
        "event_coverage_is_not_inferred_from_empty_results": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Import NOAA NCEI GOES XRS science-quality NetCDF files and official "
            "NASA DONKI events. Missing events do not establish negative labels."
        )
    )
    parser.add_argument("--path", type=Path, required=True, help="File or directory of NCEI .nc files")
    parser.add_argument("--start", required=True, help="Inclusive ISO-8601 UTC timestamp")
    parser.add_argument("--end", required=True, help="Inclusive ISO-8601 UTC timestamp")
    parser.add_argument(
        "--event-coverage-manifest",
        type=Path,
        help="Optional manually verified event-catalog coverage JSON.",
    )
    args = parser.parse_args()
    try:
        start = datetime.fromisoformat(args.start.replace("Z", "+00:00"))
        end = datetime.fromisoformat(args.end.replace("Z", "+00:00"))
        result = import_history(
            archive_path=args.path,
            start=start,
            end=end,
            event_coverage_manifest=args.event_coverage_manifest,
        )
    except (ValueError, HistoricalImportError, DatabaseError) as exc:
        print(json.dumps({"status": "unavailable", "reason": str(exc)}, indent=2))
        return 1
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
