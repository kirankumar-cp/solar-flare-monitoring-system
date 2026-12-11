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


def test_frontend_api_and_chart_thresholds_cover_real_views() -> None:
    api_js = (PROJECT_ROOT / "frontend" / "js" / "api.js").read_text(encoding="utf-8")
    charts_js = (PROJECT_ROOT / "frontend" / "js" / "charts.js").read_text(encoding="utf-8")

    assert 'live: () => request("/api/solar/live")' in api_js
    assert 'nasaCmeEvents: () => request("/api/nasa/cme-events")' in api_js
    assert 'probabilities: () => request("/api/solar/probabilities")' in api_js
    assert "1e-7" in charts_js
    assert "1e-6" in charts_js
    assert '["A",1e-8' not in charts_js
    assert '["M",1e-5' not in charts_js
    assert '["X",1e-4' not in charts_js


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
