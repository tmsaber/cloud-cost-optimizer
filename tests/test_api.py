"""
Integration tests for the FastAPI REST backend (`src/api/app.py`).
Run with: pytest tests/test_api.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
import pandas as pd
import pytest

import src.api.app as api_mod
from src.cost_optimizer import DEFAULT_MODEL_PATH

REPO_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = REPO_ROOT / "data" / "processed" / "cloud_metrics_hourly.csv"


def _patch_paths(tmp_path: Path, monkeypatch, with_csv: bool = True) -> TestClient:
    csv_copy = tmp_path / "cloud_metrics_hourly.csv"
    spot_copy = tmp_path / "spot_prices_hourly.csv"
    prov_copy = tmp_path / "ingestion_metadata.json"
    if with_csv and CSV_PATH.exists():
        pd.read_csv(CSV_PATH).to_csv(csv_copy, index=False)
        src_spot = CSV_PATH.parent / "spot_prices_hourly.csv"
        if src_spot.exists():
            pd.read_csv(src_spot).to_csv(spot_copy, index=False)
        src_prov = CSV_PATH.parent / "ingestion_metadata.json"
        if src_prov.exists():
            prov_copy.write_text(src_prov.read_text(encoding="utf-8"), encoding="utf-8")

    monkeypatch.setattr(api_mod, "DEFAULT_CSV_PATH", csv_copy)
    monkeypatch.setattr(api_mod, "DEFAULT_SPOT_PATH", spot_copy)
    monkeypatch.setattr(api_mod, "DEFAULT_PROVENANCE_PATH", prov_copy)
    monkeypatch.setattr(api_mod, "REGISTRY_DIR", tmp_path / "registry")
    monkeypatch.setattr(api_mod, "MLRUNS_DIR", tmp_path / "mlruns")
    return TestClient(api_mod.app)


def test_api_health_options_and_governance(tmp_path, monkeypatch):
    if not CSV_PATH.exists() or not DEFAULT_MODEL_PATH.exists():
        pytest.skip("Sample CSV or production model missing.")

    client = _patch_paths(tmp_path, monkeypatch)

    health = client.get("/api/health")
    assert health.status_code == 200
    h_json = health.json()
    assert h_json["status"] == "ok"
    assert h_json["simulation_mode"] is True
    assert h_json["active_champion_version"] == "v0001"

    opts = client.get("/api/options")
    assert opts.status_code == 200
    o_json = opts.json()
    assert "us-east-1" in o_json["regions"]
    assert "c5.xlarge" in o_json["instance_types"]
    assert o_json["on_demand_catalog"]["us-east-1"]["c5.xlarge"] > 0

    gov = client.get("/api/governance")
    assert gov.status_code == 200
    g_json = gov.json()
    assert g_json["passed"] is True
    assert g_json["observations"] >= 168
    assert len(g_json["schema"]) >= 8


def test_api_optimize_returns_schedule_spot_ranking_and_provenance(tmp_path, monkeypatch):
    if not CSV_PATH.exists() or not DEFAULT_MODEL_PATH.exists():
        pytest.skip("Sample CSV or production model missing.")

    client = _patch_paths(tmp_path, monkeypatch)

    res = client.post(
        "/api/optimize",
        json={
            "region": "us-east-1",
            "instance_type": "c5.xlarge",
            "current_fleet_size": 4,
            "target_utilization_pct": 70.0,
            "baseline_mode": "lower",
            "min_instances": 1,
            "max_instances": 12,
            "max_spot_fraction": 0.65,
            "min_spot_discount_pct": 0.05,
            "hysteresis_cpu_pct": 3.0,
            "burst_headroom_enabled": True,
        },
    )
    assert res.status_code == 200
    payload = res.json()
    assert len(payload["schedule"]) == 24
    assert len(payload["observed_tail"]) > 0
    assert payload["summary"]["is_simulated"] is True
    assert payload["summary"]["champion_version"] == "v0001"
    assert payload["summary"]["spot_forecast_method"] in (
        "xgboost_quantile",
        "trailing_quantile_fallback",
    )

    # Validation guard: max < min rejected with 422
    bad = client.post("/api/optimize", json={"min_instances": 8, "max_instances": 2})
    assert bad.status_code == 422


def test_api_tracking_mlops_and_rollback_safety(tmp_path, monkeypatch):
    if not CSV_PATH.exists() or not DEFAULT_MODEL_PATH.exists():
        pytest.skip("Sample CSV or production model missing.")

    client = _patch_paths(tmp_path, monkeypatch)

    trk = client.get("/api/tracking")
    assert trk.status_code == 200
    assert "runs" in trk.json() and "summary" in trk.json()

    mlops = client.get("/api/mlops")
    assert mlops.status_code == 200
    m_json = mlops.json()
    assert m_json["active_champion_version"] == "v0001"
    assert m_json["drift"]["cpu_drift"] is not None

    # Rolling back when only v0001 exists returns a 400 cleanly instead of crashing
    rb = client.post("/api/mlops/rollback", json={})
    assert rb.status_code == 400

    # Mock ingest endpoint populates fresh CSV cleanly
    ing = client.post("/api/ingest/mock", json={"lookback_days": 14})
    assert ing.status_code == 200
    assert ing.json()["is_fresh"] is True

    # Built React SPA bundle is served when present
    if (api_mod.FRONTEND_DIST_DIR / "index.html").exists():
        root = client.get("/")
        assert root.status_code == 200
        assert "Cloud Cost Optimizer" in root.text
