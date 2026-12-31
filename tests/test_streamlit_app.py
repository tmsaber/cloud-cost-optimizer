"""
Smoke tests for app/streamlit_app.py using Streamlit's AppTest harness.
Run with: pytest tests/test_streamlit_app.py -v
"""
from pathlib import Path
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.cost_optimizer import DEFAULT_MODEL_PATH

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = REPO_ROOT / "app" / "streamlit_app.py"
CSV_PATH = REPO_ROOT / "data" / "processed" / "cloud_metrics_hourly.csv"


def test_streamlit_dashboard_renders_without_errors():
    if not CSV_PATH.exists():
        pytest.skip("Sample processed CSV missing.")
    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip("Production model missing.")

    at = AppTest.from_file(str(APP_PATH), default_timeout=90)
    at.run()
    assert not at.exception
    assert len(at.title) == 1
    assert "Cloud Cost Optimizer" in at.title[0].value
    assert len(at.metric) >= 8
    assert any("Data as of" in c.value for c in at.caption)
    # Explicit simulated/estimated pricing provenance banner must be shown in mock mode
    assert any("Simulated / Estimated Pricing Notice" in w.value for w in at.warning)
    # MLOps Lifecycle tab observability
    assert len(at.tabs) == 5
    assert "MLOps Lifecycle" in [t.label for t in at.tabs]
    assert any(m.label == "Active Champion" for m in at.metric)
    assert any(m.label == "Drift Status" for m in at.metric)
    assert any(m.label == "Spot Forecaster" for m in at.metric)
    assert any(m.label == "Contract Status" for m in at.metric)


def test_streamlit_dashboard_shows_stale_banner(tmp_path):
    if not CSV_PATH.exists():
        pytest.skip("Sample processed CSV missing.")
    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip("Production model missing.")

    stale_csv = tmp_path / "stale_metrics.csv"
    df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
    df["timestamp"] = df["timestamp"] - pd.Timedelta(days=10)
    df.to_csv(stale_csv, index=False)

    at = AppTest.from_file(str(APP_PATH), default_timeout=90)
    at.run()
    at.sidebar.text_input(key="csv_path").set_value(str(stale_csv)).run()
    assert not at.exception
    assert any("Data as of" in c.value for c in at.caption)
    assert any("Stale data warning" in e.value for e in at.error)
