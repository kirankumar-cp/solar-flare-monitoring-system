from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_frontend_has_all_six_navigation_views() -> None:
    html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")

    for view in ("sun", "earth", "historical", "forecast", "events", "health"):
        assert f'data-view="{view}"' in html
        assert f'data-view-section="{view}"' in html


def test_frontend_has_official_images_but_no_video_or_ml_prediction_ui() -> None:
    html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    js = (PROJECT_ROOT / "frontend" / "js" / "app.js").read_text(encoding="utf-8").lower()

    assert "<video" not in html.lower()
    assert "/api/ml/prediction" not in js
    assert "confidence" not in js
    assert "prediction" not in js


def test_frontend_uses_official_orbital_radar_embed() -> None:
    html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")

    assert 'src="https://orbitalradar.com/orbital-eye?embed=1"' in html
    assert 'https://orbitalradar.com/orbital-eye?embed=1' in html


def test_frontend_has_full_range_live_xray_chart() -> None:
    api_js = (PROJECT_ROOT / "frontend" / "js" / "api.js").read_text(encoding="utf-8")
    charts_js = (PROJECT_ROOT / "frontend" / "js" / "charts.js").read_text(encoding="utf-8")
    index_html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")

    assert 'live: () => request("/api/solar/live")' in api_js
    assert 'nasaCmeEvents: () => request("/api/nasa/cme-events")' in api_js
    assert 'probabilities: () => request("/api/solar/probabilities")' in api_js
    assert "function renderXrayChart(observations, hours)" in charts_js
    assert 'label:"GOES X-ray flux"' in charts_js
    assert 'id="live-xray-chart"' in index_html
    assert "<h2>GOES X-ray flux history</h2>" in index_html
    assert 'data-range="6"' in index_html
    assert 'data-range="24"' in index_html
    assert 'data-range="168"' in index_html
    for flare_class in ("B", "C"):
        assert f'data-class="{flare_class}"' in index_html
    assert 'data-class="M"' not in index_html
    assert 'data-class="X"' not in index_html


def test_frontend_uses_central_production_api_and_logs_endpoint_errors() -> None:
    frontend_root = PROJECT_ROOT / "frontend"
    frontend_source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in frontend_root.rglob("*")
        if path.is_file() and path.suffix in {".js", ".html"}
    )
    api_js = (frontend_root / "js" / "api.js").read_text(encoding="utf-8")

    assert 'window.SOLAR_API_BASE_URL || "https://solar-flare-monitoring-system.onrender.com"' in api_js
    assert frontend_source.count("fetch(") == 1
    assert "localhost:8000" not in frontend_source
    assert "127.0.0.1:8000" not in frontend_source
    for endpoint in (
        "/api/solar/current",
        "/api/solar/live",
        "/api/solar/history",
        "/api/solar/status",
        "/api/solar/probabilities",
        "/api/nasa/status",
        "/api/nasa/events",
        "/api/database/status",
        "/api/earth/image",
    ):
        assert endpoint in api_js
    assert "SUPABASE_DB_URL" not in frontend_source
    assert "NASA_API_KEY" not in frontend_source
    assert "console.error" in api_js


def test_frontend_has_official_sun_and_earth_observation_images() -> None:
    html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    api_js = (PROJECT_ROOT / "frontend" / "js" / "api.js").read_text(encoding="utf-8")

    assert "suvi/primary/195/latest.png" in html
    assert 'id="earth-observation-image"' in html
    assert 'earthImage: () => request("/api/earth/image")' in api_js


def test_frontend_shows_current_activity_risk_and_has_no_history_date_filters() -> None:
    html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    app_js = (PROJECT_ROOT / "frontend" / "js" / "app.js").read_text(encoding="utf-8")

    assert 'id="activity-risk-card"' in html
    assert 'id="sun-risk"' in html
    assert "current.elevated_xray_activity" in app_js
    assert 'label.textContent="ELEVATED ACTIVITY"' in app_js
    assert 'label.textContent="ALL CLEAR"' in app_js
    assert "history-start" not in html + app_js
    assert "history-end" not in html + app_js
    assert "history-filter" not in html + app_js
