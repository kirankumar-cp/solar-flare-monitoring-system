from pathlib import Path

from ml import download_noaa_history as download_module


def test_download_history_collects_validated_files(tmp_path, monkeypatch) -> None:
    fake_url = (
        "https://example.test/goes15/xrsf-l2-avg1m_science/2020/01/"
        "sci_xrsf-l2-avg1m_g15_d20200105_v2-2-1.nc"
    )

    monkeypatch.setattr(
        download_module,
        "_list_month_urls",
        lambda satellite, *, start, end: [fake_url] if satellite == 15 else [],
    )

    def fake_download(url: str, target: Path) -> tuple[bool, int]:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"stub")
        return True, 4

    monkeypatch.setattr(download_module, "_download_file", fake_download)
    monkeypatch.setattr(
        download_module,
        "_verify_downloaded_file",
        lambda path, *, expected_satellite: {
            "file": str(path),
            "satellite": expected_satellite,
            "first_timestamp": "2020-01-05T00:00:00+00:00",
            "last_timestamp": "2020-01-05T23:59:00+00:00",
            "flux_units": "W/m2",
            "record_count": 1440,
        },
    )

    result = download_module.download_history(
        start="2020-01-05T00:00:00Z",
        end="2020-01-05T23:59:00Z",
        satellites=[15],
        output_dir=tmp_path,
        import_to_database=False,
    )

    assert result["status"] == "completed"
    assert result["downloaded_file_count"] == 1
    assert result["verified_records"] == 1440
    assert (tmp_path / "goes15" / "xrsf-l2-avg1m_science" / "2020" / "01" / "sci_xrsf-l2-avg1m_g15_d20200105_v2-2-1.nc").exists()


def test_download_history_reuses_existing_validated_file(tmp_path, monkeypatch) -> None:
    filename = "sci_xrsf-l2-avg1m_g15_d20200105_v2-2-1.nc"
    target = (
        tmp_path
        / "goes15"
        / "xrsf-l2-avg1m_science"
        / "2020"
        / "01"
        / filename
    )
    target.parent.mkdir(parents=True)
    target.write_bytes(b"existing")
    fake_url = (
        "https://example.test/goes15/xrsf-l2-avg1m_science/2020/01/"
        + filename
    )
    monkeypatch.setattr(
        download_module,
        "_list_month_urls",
        lambda satellite, *, start, end: [fake_url],
    )
    def fail_download(*_args, **_kwargs):
        raise AssertionError("Existing files must not be downloaded again.")

    monkeypatch.setattr(download_module, "_download_file", fail_download)
    monkeypatch.setattr(
        download_module,
        "_verify_downloaded_file",
        lambda path, *, expected_satellite: {
            "file": str(path),
            "satellite": expected_satellite,
            "first_timestamp": "2020-01-05T00:00:00+00:00",
            "last_timestamp": "2020-01-05T23:59:00+00:00",
            "flux_units": "W/m2",
            "record_count": 1440,
        },
    )

    result = download_module.download_history(
        start="2020-01-05T00:00:00Z",
        end="2020-01-05T23:59:00Z",
        satellites=[15],
        output_dir=tmp_path,
        import_to_database=False,
    )

    assert result["status"] == "completed"
    assert result["downloaded_file_count"] == 1
    assert target.read_bytes() == b"existing"
