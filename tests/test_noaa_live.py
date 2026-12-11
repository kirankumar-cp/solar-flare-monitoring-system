"""Manual live NOAA connectivity check.

Run from the solar-flare-monitor directory:
    python -m tests.test_noaa_live
"""

from backend.noaa_service import NOAAService, NOAAServiceError


def main() -> None:
    try:
        observation = NOAAService().fetch_latest_observation()
    except NOAAServiceError as exc:
        print(f"NOAA live-data check failed: {exc}")
        raise SystemExit(1) from exc

    print("Latest valid NOAA GOES X-ray observation:")
    for field in ("time_tag", "satellite", "flux", "observed_flux", "energy"):
        print(f"{field}: {observation.get(field)}")


if __name__ == "__main__":
    main()
