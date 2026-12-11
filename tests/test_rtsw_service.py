from unittest.mock import MagicMock

from backend.noaa_service import NOAAService


def test_rtsw_wind_feed_normalizes_units_and_source() -> None:
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = [
        {
            "time_tag": "2026-01-01T12:00:00",
            "active": True,
            "source": "SOLAR1",
            "proton_speed": 400.5,
            "proton_density": 3.25,
            "overall_quality": 0,
        }
    ]
    session = MagicMock()
    session.get.return_value = response

    records = NOAAService(session=session).fetch_recent_solar_wind()

    assert records[0]["time_tag"] == "2026-01-01T12:00:00Z"
    assert records[0]["source"] == "SOLAR1"
    assert records[0]["speed_km_s"] == 400.5
    assert records[0]["density_cm3"] == 3.25


def test_rtsw_magnetic_feed_normalizes_bz_and_bt() -> None:
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = [
        {
            "time_tag": "2026-01-01T12:00:00",
            "active": True,
            "source": "SOLAR1",
            "bt": 5.12,
            "bz_gsm": -2.25,
            "bz_gse": -1.75,
            "overall_quality": 0,
        }
    ]
    session = MagicMock()
    session.get.return_value = response

    records = NOAAService(session=session).fetch_recent_magnetic_field()

    assert records[0]["source"] == "SOLAR1"
    assert records[0]["bt_nT"] == 5.12
    assert records[0]["bz_gsm_nT"] == -2.25
    assert records[0]["bz_gse_nT"] == -1.75
