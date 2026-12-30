"""
Tests for src/cost_optimizer.py.
Run with: pytest tests/test_cost_optimizer.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest

from src.cost_optimizer import (
    DEFAULT_MODEL_PATH,
    OptimizerConfig,
    build_future_exog,
    build_schedule,
    build_schedule_from_forecast,
    price_schedule,
    required_instances,
    run_optimizer,
    summarize_savings,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = REPO_ROOT / "data" / "processed" / "cloud_metrics_hourly.csv"
PROD_MODEL_PATH = DEFAULT_MODEL_PATH


def test_optimizer_config_validation():
    with pytest.raises(ValueError, match="baseline_mode"):
        OptimizerConfig(baseline_mode="invalid")
    with pytest.raises(ValueError, match="current_fleet_size"):
        OptimizerConfig(current_fleet_size=0)
    with pytest.raises(ValueError, match="target_utilization_pct"):
        OptimizerConfig(target_utilization_pct=0)


def test_required_instances_ceiling_and_floor():
    cfg = OptimizerConfig(current_fleet_size=4, target_utilization_pct=70.0)
    cpu = pd.Series([0.0, 17.5, 35.0, 70.0, 90.0])
    counts = required_instances(cpu, cfg)
    assert list(counts) == [1, 1, 2, 4, 6]


def test_build_future_exog_blocks_leakage_by_default():
    idx = pd.date_range("2026-09-01", periods=10, freq="h", tz="UTC")
    history = pd.DataFrame({"spot_price_avg": 0.07, "is_weekend": 0}, index=idx)

    with pytest.raises(ValueError, match="UNKNOWN_AT_FORECAST_TIME"):
        build_future_exog(history, 24, exog_columns=["spot_price_avg"], allow_persisted_spot=False)

    exog = build_future_exog(
        history, 24, exog_columns=["hour_of_day", "day_of_week", "is_weekend"], allow_persisted_spot=False
    )
    assert len(exog) == 24
    assert list(exog.columns) == ["hour_of_day", "day_of_week", "is_weekend"]


def test_build_schedule_baseline_modes():
    idx = pd.date_range("2026-09-22", periods=4, freq="h", tz="UTC")
    point = pd.Series([50.0, 50.0, 50.0, 50.0], index=idx)
    conf = pd.DataFrame(
        {"cpu_lower": [20.0, 20.0, 20.0, 20.0], "cpu_upper": [80.0, 80.0, 80.0, 80.0]},
        index=idx,
    )

    sched_lower = build_schedule_from_forecast(
        point, conf, 0.07, OptimizerConfig(baseline_mode="lower")
    )
    sched_point = build_schedule_from_forecast(
        point, conf, 0.07, OptimizerConfig(baseline_mode="point")
    )
    # At 4 fleet, 70% target: lower=20%->2, point=50%->3, upper=80%->5
    assert (sched_lower["on_demand_count"] == 2).all()
    assert (sched_lower["spot_count"] == 3).all()
    assert (sched_point["on_demand_count"] == 3).all()
    assert (sched_point["spot_count"] == 2).all()


def test_price_schedule_and_run_optimizer_end_to_end():
    if not CSV_PATH.exists() or not PROD_MODEL_PATH.exists():
        pytest.skip("Sample data or production model missing.")

    priced, summary = run_optimizer(str(CSV_PATH), str(PROD_MODEL_PATH))
    assert len(priced) == 24
    assert (priced["total_instances"] == priced["on_demand_count"] + priced["spot_count"]).all()
    assert (priced["optimized_total_cost"] <= priced["naive_all_on_demand_cost"]).all()
    assert summary["horizon_hours"] == 24
    assert summary["total_savings"] >= 0


def test_all_default_model_paths_resolve_to_single_production_file():
    import json
    from src.pipeline import daily_pipeline

    app_text = (REPO_ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    assert "DEFAULT_MODEL_PATH as _DEFAULT_MODEL_PATH" in app_text
    assert "DEFAULT_MODEL_PATH = str(_DEFAULT_MODEL_PATH)" in app_text

    expected = (REPO_ROOT / "models" / "production" / "sarimax_cpu_model.pkl").resolve()
    assert DEFAULT_MODEL_PATH.resolve() == expected
    assert daily_pipeline.MODEL_PATH.resolve() == expected

    # Only one .pkl model artifact should exist under models/
    pkl_files = [p.resolve() for p in (REPO_ROOT / "models").rglob("*.pkl")]
    assert pkl_files == [expected]

    # Notebooks must reference the production model path (never models/sarimax_cpu_model.pkl)
    nb03 = json.loads((REPO_ROOT / "notebooks" / "03_sarimax_5fold_fixed.ipynb").read_text(encoding="utf-8"))
    nb03_src = "\n".join("".join(c.get("source", [])) for c in nb03["cells"])
    assert "../models/sarimax_cpu_model.pkl" not in nb03_src
    assert "DEFAULT_MODEL_PATH as MODEL_PATH" in nb03_src

    nb05 = json.loads((REPO_ROOT / "notebooks" / "05_xgboost_vs_sarimax.ipynb").read_text(encoding="utf-8"))
    nb05_src = "\n".join("".join(c.get("source", [])) for c in nb05["cells"])
    assert "../models/production/sarimax_cpu_model.pkl" in nb05_src
