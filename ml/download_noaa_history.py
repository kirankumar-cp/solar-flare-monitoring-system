"""Download authentic NOAA NCEI GOES XRS science-quality NetCDF files."""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import requests
from netCDF4 import Dataset, num2date

from backend.config import PROJECT_ROOT
from ml.import_noaa_history import HistoricalImportError, import_history

ARCHIVE_BASE_URL = (
    "https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/science/xrs"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "noaa_history"
DEFAULT_SATELLITES = (8, 9, 10, 11, 12, 13, 14, 15)
FILE_PATTERN = re.compile(
    r"sci_xrsf-l2-avg1m_g(?P<satellite>\d+)_d(?P<date>\d{8})_.*\.nc$",
    re.IGNORECASE,
)


def _parse_utc(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _month_range(start: datetime, end: datetime) -> list[datetime]:
    start_month = datetime(start.year, start.month, 1, tzinfo=timezone.utc)
    end_month = datetime(end.year, end.month, 1, tzinfo=timezone.utc)
    months: list[datetime] = []
    current = start_month
    while current <= end_month:
        months.append(current)
        if current.month == 12:
            current = datetime(current.year + 1, 1, 1, tzinfo=timezone.utc)
        else:
            current = datetime(current.year, current.month + 1, 1, tzinfo=timezone.utc)
    return months


def _list_month_urls(satellite: int, *, start: datetime, end: datetime) -> list[str]:
    urls: list[str] = []
    for month_start in _month_range(start, end):
        month_url = (
            f"{ARCHIVE_BASE_URL}/goes{satellite}/xrsf-l2-avg1m_science/"
            f"{month_start.year}/{month_start.month:02d}/"
        )
        try:
            response = requests.get(month_url, timeout=20)
            response.raise_for_status()
        except (requests.RequestException, ValueError):
            continue
        matches = re.findall(r'href=["\']([^"\']+)["\']', response.text)
        for href in matches:
            if not href.lower().endswith(".nc"):
                continue
            full_url = urljoin(month_url, href)
            if not FILE_PATTERN.search(full_url.split("/")[-1]):
                continue
            filename_date = FILE_PATTERN.search(full_url.split("/")[-1])
            if filename_date is None:
                continue
            file_day = datetime.strptime(filename_date.group("date"), "%Y%m%d").replace(
                tzinfo=timezone.utc
            )
            if start.date() <= file_day.date() <= end.date():
                urls.append(full_url)
    return sorted(set(urls))


def _download_file(url: str, target: Path) -> tuple[bool, int]:
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_path = target.with_suffix(target.suffix + ".part")
    existing_size = temp_path.stat().st_size if temp_path.exists() else 0
    headers: dict[str, str] = {}
    if existing_size:
        headers["Range"] = f"bytes={existing_size}-"
    try:
        with requests.get(url, stream=True, timeout=30, headers=headers) as response:
            response.raise_for_status()
            if not response.headers.get("Content-Length") and existing_size:
                temp_path.unlink(missing_ok=True)
                existing_size = 0
            mode = "ab" if existing_size else "wb"
            total = 0
            with open(temp_path, mode) as handle:
                for chunk in response.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    total += len(chunk)
    except requests.RequestException:
        if temp_path.exists():
            return False, existing_size
        return False, 0

    final_size = temp_path.stat().st_size if temp_path.exists() else 0
    if final_size > 0:
        os.replace(temp_path, target)
        return True, final_size
    return False, 0


def _verify_downloaded_file(path: Path, *, expected_satellite: int) -> dict[str, Any]:
    try:
        with Dataset(path, mode="r") as dataset:
            required = {"time", "xrsb_flux", "xrsb_flag"}
            missing = sorted(required.difference(dataset.variables))
            if missing:
                raise HistoricalImportError(f"{path.name} is missing variables: {missing}")
            flux_variable = dataset.variables["xrsb_flux"]
            time_variable = dataset.variables["time"]
            flag_variable = dataset.variables["xrsb_flag"]
            if not hasattr(flux_variable, "units") or not str(flux_variable.units).lower():
                raise HistoricalImportError(f"{path.name} has an unreadable xrsb_flux units attribute.")
            normalized_units = str(flux_variable.units).lower().replace(" ", "").replace("^", "")
            if "w/m2" not in normalized_units and "wm-2" not in normalized_units and "wm2" not in normalized_units:
                raise HistoricalImportError(f"{path.name} uses unexpected xrsb_flux units: {flux_variable.units!r}.")
            times = num2date(
                time_variable[:],
                units=time_variable.units,
                calendar=getattr(time_variable, "calendar", "standard"),
                only_use_cftime_datetimes=False,
                only_use_python_datetimes=True,
            )
            if len(times) == 0:
                raise HistoricalImportError(f"{path.name} contains no valid timestamps.")
            first_timestamp = times[0]
            last_timestamp = times[-1]
            if getattr(first_timestamp, "tzinfo", None) is None:
                first_timestamp = first_timestamp.replace(tzinfo=timezone.utc)
            if getattr(last_timestamp, "tzinfo", None) is None:
                last_timestamp = last_timestamp.replace(tzinfo=timezone.utc)
            name_match = FILE_PATTERN.search(path.name)
            if name_match is None:
                raise HistoricalImportError(f"{path.name} does not match the NOAA science archive naming convention.")
            file_satellite = int(name_match.group("satellite"))
            if file_satellite != expected_satellite:
                raise HistoricalImportError(
                    f"{path.name} declares GOES-{file_satellite} but was saved under GOES-{expected_satellite}."
                )
            if len(dataset.variables["xrsb_flux"][:]) != len(flag_variable[:]):
                raise HistoricalImportError(f"{path.name} has inconsistent flux and flag lengths.")
            return {
                "file": str(path),
                "satellite": file_satellite,
                "first_timestamp": first_timestamp.isoformat(),
                "last_timestamp": last_timestamp.isoformat(),
                "flux_units": str(flux_variable.units),
                "record_count": int(len(times)),
            }
    except (OSError, KeyError, AttributeError, TypeError, ValueError) as exc:
        raise HistoricalImportError(f"{path.name} failed NOAA archive validation: {exc}") from exc


def _missing_intervals(dates: list[datetime]) -> list[dict[str, str]]:
    if not dates:
        return []
    ordered = sorted(set(dates))
    gaps: list[dict[str, str]] = []
    for previous, current in zip(ordered, ordered[1:]):
        if current - previous > timedelta(days=1):
            gaps.append(
                {
                    "from": previous.isoformat(),
                    "to": current.isoformat(),
                    "missing_days": str((current - previous).days - 1),
                }
            )
    return gaps


def download_history(
    *,
    start: datetime | str,
    end: datetime | str,
    satellites: list[int] | tuple[int, ...] | None = None,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    import_to_database: bool = True,
) -> dict[str, Any]:
    """Download authentic GOES XRS science files and optionally import them."""
    start_dt = _parse_utc(start) if not isinstance(start, datetime) else start
    end_dt = _parse_utc(end) if not isinstance(end, datetime) else end
    if start_dt is None or end_dt is None or start_dt >= end_dt:
        raise ValueError("A valid UTC start and end date range is required.")
    if satellites is None:
        satellites = list(DEFAULT_SATELLITES)
    selected = sorted(set(int(satellite) for satellite in satellites))
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    downloaded: list[str] = []
    validated_files: list[dict[str, Any]] = []
    errors: list[str] = []
    for satellite in selected:
        archive_urls = _list_month_urls(satellite, start=start_dt, end=end_dt)
        if not archive_urls:
            errors.append(
                f"No accessible GOES-{satellite} science files were found for the requested dates."
            )
            continue
        for url in archive_urls:
            filename = url.split("/")[-1]
            match = FILE_PATTERN.search(filename)
            if match is None:
                continue
            day = datetime.strptime(match.group("date"), "%Y%m%d").replace(
                tzinfo=timezone.utc
            )
            if not (start_dt.date() <= day.date() <= end_dt.date()):
                continue
            file_destination = (
                output_path
                / f"goes{satellite}"
                / "xrsf-l2-avg1m_science"
                / str(day.year)
                / f"{day.month:02d}"
                / filename
            )
            try:
                if file_destination.exists():
                    validated = _verify_downloaded_file(
                        file_destination, expected_satellite=satellite
                    )
                    downloaded.append(str(file_destination))
                    validated_files.append(validated)
                    continue
                downloaded_ok, _ = _download_file(url, file_destination)
                if not downloaded_ok and not file_destination.exists():
                    errors.append(f"Download failed for {filename} ({url}).")
                    continue
                if file_destination.exists():
                    validated = _verify_downloaded_file(file_destination, expected_satellite=satellite)
                    downloaded.append(str(file_destination))
                    validated_files.append(validated)
            except (HistoricalImportError, OSError, ValueError) as exc:
                errors.append(f"{filename}: {exc}")

    if not downloaded:
        return {
            "status": "manual_required",
            "source": "NOAA NCEI",
            "archive_base_url": ARCHIVE_BASE_URL,
            "requested_start": start_dt.isoformat(),
            "requested_end": end_dt.isoformat(),
            "download_dir": str(output_path),
            "manual_steps": [
                {
                    "satellite": satellite,
                    "directory": f"{ARCHIVE_BASE_URL}/goes{satellite}/xrsf-l2-avg1m_science/",
                }
                for satellite in selected
            ],
            "downloaded_file_count": 0,
            "downloaded_files": [],
            "errors": errors,
            "warning": "No official NOAA NCEI files could be downloaded automatically. Use the archive links listed above.",
        }

    if not validated_files:
        return {
            "status": "validation_failed",
            "source": "NOAA NCEI",
            "archive_base_url": ARCHIVE_BASE_URL,
            "requested_start": start_dt.isoformat(),
            "requested_end": end_dt.isoformat(),
            "download_dir": str(output_path),
            "downloaded_file_count": len(downloaded),
            "downloaded_files": downloaded,
            "validation_errors": errors,
            "warning": "Files were downloaded but failed NOAA NCEI validation checks; no data was imported.",
        }

    dates = [
        _parse_utc(item["first_timestamp"]) or _parse_utc(item["last_timestamp"])
        for item in validated_files
        if item.get("first_timestamp") or item.get("last_timestamp")
    ]
    summary: dict[str, Any] = {
        "status": "completed",
        "source": "NOAA NCEI",
        "archive_base_url": ARCHIVE_BASE_URL,
        "requested_start": start_dt.isoformat(),
        "requested_end": end_dt.isoformat(),
        "requested_satellites": selected,
        "download_dir": str(output_path),
        "downloaded_file_count": len(downloaded),
        "downloaded_files": downloaded,
        "downloaded_date_start": min(date for date in dates).isoformat() if dates else None,
        "downloaded_date_end": max(date for date in dates).isoformat() if dates else None,
        "missing_intervals": _missing_intervals(dates),
        "validation_errors": errors,
        "verified_records": sum(int(item["record_count"]) for item in validated_files),
        "validated_files": validated_files,
    }

    if import_to_database:
        try:
            import_result = import_history(
                archive_path=output_path,
                start=start_dt,
                end=end_dt,
                event_coverage_manifest=None,
            )
            summary["import_result"] = import_result
            summary["import_status"] = import_result.get("status", "unknown")
        except (HistoricalImportError, ValueError) as exc:
            summary["import_status"] = "failed"
            summary["import_error"] = str(exc)
            summary["import_result"] = {
                "status": "unavailable",
                "reason": str(exc),
            }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Download and validate official NOAA NCEI GOES XRS science-quality NetCDF files "
            "for a requested UTC date range."
        )
    )
    parser.add_argument("--start", required=True, help="Inclusive UTC start datetime (ISO-8601)")
    parser.add_argument("--end", required=True, help="Inclusive UTC end datetime (ISO-8601)")
    parser.add_argument(
        "--satellites",
        default="8,9,10,11,12,13,14,15",
        help="Comma-separated GOES satellites to inspect (default: 8,9,10,11,12,13,14,15)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save verified NOAA NCEI files (default: data/noaa_history)",
    )
    parser.add_argument(
        "--no-import",
        action="store_true",
        help="Download and validate only; do not import into Supabase.",
    )
    args = parser.parse_args()
    start_dt = _parse_utc(args.start)
    end_dt = _parse_utc(args.end)
    if start_dt is None or end_dt is None:
        raise SystemExit("Use valid ISO-8601 UTC timestamps for --start and --end.")
    satellites = [int(item.strip()) for item in str(args.satellites).split(",") if item.strip()]
    if not satellites:
        raise SystemExit("At least one GOES satellite is required.")
    try:
        result = download_history(
            start=start_dt,
            end=end_dt,
            satellites=satellites,
            output_dir=args.output_dir,
            import_to_database=not args.no_import,
        )
    except (ValueError, OSError) as exc:
        print(json.dumps({"status": "unavailable", "reason": str(exc)}, indent=2))
        return 1
    print(json.dumps(result, indent=2))
    return 0 if result.get("status") in {"completed", "manual_required"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
