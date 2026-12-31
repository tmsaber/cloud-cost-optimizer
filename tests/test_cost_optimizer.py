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
    apply_sizing_hysteresis,
    build_future_exog,
    build_schedule,
    build_schedule_from_forecast,
    estimate_burst_headroom_pct,
    price_schedule,
    required_instances,
    run_optimizer,
    select_best_spot_target,
    summarize_savings,
)
from src.data.provenance import SourceKind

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


def test_select_best_spot_target_prefers_lower_risk_adjusted_cost():
    idx = pd.date_range("2026-09-15", periods=48, freq="h", tz="UTC")
    rows = []
    for ts in idx:
        # c5.xlarge in us-east-1a: median 0.065, calm max 0.068
        rows.append({
            "timestamp": ts, "instance_type": "c5.xlarge", "availability_zone": "us-east-1a",
            "spot_price_avg": 0.065, "spot_price_max": 0.068, "price_source": "mock_simulated",
        })
        # c5.xlarge in us-east-1b: same median 0.065, frequent spikes to 0.16
        rows.append({
            "timestamp": ts, "instance_type": "c5.xlarge", "availability_zone": "us-east-1b",
            "spot_price_avg": 0.065, "spot_price_max": 0.160, "price_source": "mock_simulated",
        })
        # m5.xlarge in us-east-1a: higher Spot 0.080
        rows.append({
            "timestamp": ts, "instance_type": "m5.xlarge", "availability_zone": "us-east-1a",
            "spot_price_avg": 0.080, "spot_price_max": 0.085, "price_source": "mock_simulated",
        })

    best, ranking = select_best_spot_target(pd.DataFrame(rows), region="us-east-1", risk_weight=0.5)
    assert len(ranking) == 3
    assert best.instance_type == "c5.xlarge"
    assert best.availability_zone == "us-east-1a"
    assert best.on_demand_source == SourceKind.STATIC_CATALOG_ESTIMATE
    assert best.spot_source == SourceKind.MOCK_SIMULATED


def test_economic_cutoff_and_max_spot_fraction_fallback():
    idx = pd.date_range("2026-09-22", periods=4, freq="h", tz="UTC")
    point = pd.Series([50.0] * 4, index=idx)
    conf = pd.DataFrame({"cpu_lower": [20.0] * 4, "cpu_upper": [80.0] * 4}, index=idx)

    # Spot price too close to On-Demand -> triggers 100% On-Demand fallback
    cfg_cutoff = OptimizerConfig(
        on_demand_price_per_hour=0.17,
        baseline_mode="lower",
        min_spot_discount_pct=0.05,
    )
    sched_cutoff = build_schedule_from_forecast(
        point, conf, last_spot_price=0.165, config=cfg_cutoff, spot_p95_price=0.18
    )
    assert (sched_cutoff["spot_count"] == 0).all()
    assert (sched_cutoff["on_demand_count"] == sched_cutoff["total_instances"]).all()
    assert (sched_cutoff["allocation_mode"] == "economic_cutoff_on_demand").all()

    # Low Spot price, but max_spot_fraction=0.25 caps Spot to 1 out of 5 instances
    cfg_cap = OptimizerConfig(
        on_demand_price_per_hour=0.17,
        baseline_mode="lower",
        max_spot_fraction=0.25,
    )
    sched_cap = build_schedule_from_forecast(
        point, conf, last_spot_price=0.06, config=cfg_cap, spot_p95_price=0.07
    )
    assert (sched_cap["total_instances"] == 5).all()
    assert (sched_cap["spot_count"] == 1).all()
    assert (sched_cap["on_demand_count"] == 4).all()

    priced = price_schedule(sched_cap, cfg_cap)
    summary = summarize_savings(priced)
    assert summary["p95_spike_total_cost"] >= summary["optimized_cost"]
    assert summary["interruption_fallback_total_cost"] == summary["naive_all_on_demand_cost"]
    assert summary["on_demand_source"] == SourceKind.MANUAL_OVERRIDE.value
    assert summary["is_simulated"] is True


def test_min_max_bounds_burst_headroom_and_hysteresis():
    idx = pd.date_range("2026-09-22", periods=5, freq="h", tz="UTC")
    # Small oscillation around 35% that would normally flip ceil(4 * 35/70) between 2 and 3
    cpu = pd.Series([35.0, 35.5, 34.8, 35.4, 85.0], index=idx)
    cfg = OptimizerConfig(
        current_fleet_size=4,
        target_utilization_pct=70.0,
        min_instances=2,
        max_instances=4,
        hysteresis_cpu_pct=5.0,
    )
    raw = required_instances(cpu, cfg)
    assert list(raw) == [2, 3, 2, 3, 4]  # clamped at max_instances=4 on 85%

    smoothed = apply_sizing_hysteresis(raw, cpu, cfg, initial_count=2)
    # 35.5% on 2 instances = 71% > 70% target -> safe scale-up to 3, then holds 3 without 3->2->3 churn
    assert list(smoothed) == [2, 3, 3, 3, 4]

    hist = pd.DataFrame({"cpu_avg": [40.0, 42.0], "cpu_max": [50.0, 52.0]})
    assert estimate_burst_headroom_pct(hist) == pytest.approx(5.0)

    # Flat drop from current_fleet_size=4 (~70% implied) to 25% must scale down immediately
    idx_drop = pd.date_range("2026-09-22", periods=4, freq="h", tz="UTC")
    flat_low = pd.Series([25.0] * 4, index=idx_drop)
    cfg_drop = OptimizerConfig(current_fleet_size=4, target_utilization_pct=70.0, min_instances=1, hysteresis_cpu_pct=5.0)
    raw_drop = required_instances(flat_low, cfg_drop)
    assert list(apply_sizing_hysteresis(raw_drop, flat_low, cfg_drop, initial_count=4)) == [2, 2, 2, 2]


def test_select_best_spot_target_rejects_region_mismatch():
    idx = pd.date_range("2026-09-15", periods=12, freq="h", tz="UTC")
    spot_df = pd.DataFrame({
        "timestamp": idx,
        "instance_type": ["c5.xlarge"] * 12,
        "availability_zone": ["us-east-1a"] * 12,
        "spot_price_avg": [0.068] * 12,
        "spot_price_max": [0.072] * 12,
        "price_source": ["mock_simulated"] * 12,
    })
    with pytest.raises(ValueError, match="No Spot pricing rows match region 'eu-central-1'"):
        select_best_spot_target(spot_df, region="eu-central-1")


def test_savings_plan_tier_and_multi_az_spot_diversification():
    from src.cost_optimizer import select_diversified_spot_targets

    idx = pd.date_range("2026-09-15", periods=24, freq="h", tz="UTC")
    pt = pd.Series([60.0] * 24, index=idx)
    ci = pd.DataFrame({"cpu_lower": [50.0] * 24, "cpu_upper": [70.0] * 24}, index=idx)

    cfg_base = OptimizerConfig(
        on_demand_price_per_hour=0.20,
        current_fleet_size=4,
        target_utilization_pct=70.0,
        max_spot_fraction=0.5,
        reserved_instances=0,
    )
    cfg_sp = OptimizerConfig(
        on_demand_price_per_hour=0.20,
        current_fleet_size=4,
        target_utilization_pct=70.0,
        max_spot_fraction=0.5,
        reserved_instances=2,
        savings_plan_discount_pct=0.30,
    )
    sched = build_schedule_from_forecast(pt, ci, last_spot_price=0.08, config=cfg_base)
    p_base = price_schedule(sched, cfg_base)
    p_sp = price_schedule(sched, cfg_sp)
    assert float(p_base["reserved_cost"].sum()) == 0.0
    assert float(p_sp["reserved_cost"].sum()) > 0.0
    assert float(p_sp["optimized_total_cost"].sum()) < float(p_base["optimized_total_cost"].sum())
    assert float(p_sp["naive_all_on_demand_cost"].sum()) == pytest.approx(
        float(p_base["naive_all_on_demand_cost"].sum())
    )

    spot_df = pd.DataFrame({
        "timestamp": list(idx) + list(idx),
        "instance_type": ["c5.xlarge"] * 48,
        "availability_zone": ["us-east-1a"] * 24 + ["us-east-1b"] * 24,
        "spot_price_avg": [0.060] * 24 + [0.070] * 24,
        "spot_price_max": [0.068] * 24 + [0.090] * 24,
        "price_source": ["mock_simulated"] * 48,
    })
    quote, allocs, _ = select_diversified_spot_targets(
        spot_df, region="us-east-1", instance_type="c5.xlarge", max_azs=2
    )
    assert len(allocs) == 2
    assert sum(a["share_pct"] for a in allocs) == pytest.approx(100.0, abs=0.2)
    assert all(a["share_pct"] <= 60.0 for a in allocs)
    assert "+" in quote.availability_zone


def test_run_rolling_backtest_computes_realized_savings_and_sla():
    from src.cost_optimizer import load_history, load_model_spec, run_rolling_backtest

    csv_path = Path(__file__).resolve().parents[1] / "data" / "processed" / "cloud_metrics_hourly.csv"
    if not csv_path.exists() or not DEFAULT_MODEL_PATH.exists():
        pytest.skip("Sample CSV or production model missing.")

    hist = load_history(csv_path)
    spec = load_model_spec(DEFAULT_MODEL_PATH)
    cfg = OptimizerConfig(current_fleet_size=4, target_utilization_pct=70.0)
    days_df, smry = run_rolling_backtest(hist, "sarimax", spec, cfg, window_days=5)

    assert smry["days_evaluated"] >= 3
    assert smry["total_hours"] >= 72
    assert smry["total_realized_cost"] <= smry["total_all_on_demand_cost"]
    assert smry["avg_daily_mae"] >= 0.0
    assert len(days_df) == smry["days_evaluated"]
