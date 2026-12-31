"""
Tests for src/models/spot_forecaster.py, per-hour Spot cutoff optimization,
and Docker packaging configs.
Run with: pytest tests/test_spot_forecaster.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml

from src.cost_optimizer import OptimizerConfig, build_schedule_from_forecast, summarize_savings
from src.data.provenance import SourceKind
from src.models.spot_forecaster import (
    SPOT_MAX_LOOKBACK,
    build_spot_forecast_features,
    build_spot_training_table,
    forecast_spot_prices,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _periodic_spot_df(hours: int = 360) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    idx = pd.date_range("2026-01-01", periods=hours, freq="h", tz="UTC")
    # Strong repeatable diurnal pattern: cheap overnight (~0.04), expensive peak (~0.14)
    hour = idx.hour.to_numpy()
    signal = 0.08 + 0.05 * np.sin(2.0 * np.pi * (hour - 6) / 24.0)
    avg = np.clip(signal + rng.normal(0.0, 0.002, size=hours), 0.02, 0.20)
    max_s = avg + np.where((hour >= 12) & (hour <= 16), 0.02, 0.003)
    return pd.DataFrame({"timestamp": idx, "spot_price_avg": avg, "spot_price_max": max_s})


def test_spot_training_table_has_no_future_leakage():
    df = _periodic_spot_df(120).set_index("timestamp")
    X, y_avg, y_max = build_spot_training_table(df, horizon=24)
    assert not X.empty
    assert len(X) == len(y_avg) == len(y_max)
    assert set(X["horizon_step"].unique()) == set(range(1, 25))
    assert (X["spot_lag_1"] >= 0).all()

    X_fut, fut_idx = build_spot_forecast_features(df, horizon=24)
    assert len(X_fut) == 24
    assert fut_idx[0] == df.index[-1] + pd.Timedelta(hours=1)
    assert X_fut["spot_lag_1"].nunique() == 1
    assert X_fut["spot_lag_1"].iloc[0] == df["spot_price_avg"].iloc[-1]


def test_spot_forecaster_validates_periodic_series_and_falls_back_on_short():
    periodic = _periodic_spot_df(360)
    res = forecast_spot_prices(periodic, horizon=24, n_folds=3)
    assert res.method == "xgboost_quantile"
    assert res.validated_better_than_baseline is True
    assert res.cv_mae_model is not None and res.cv_mae_baseline is not None
    assert res.cv_mae_model < res.cv_mae_baseline
    assert len(res.p50) == 24
    assert (res.p50 > 0).all()
    assert (res.p95 >= res.p50).all()

    # Too short -> must fall back safely to trailing baseline
    short = _periodic_spot_df(SPOT_MAX_LOOKBACK + 10)
    fb = forecast_spot_prices(short, horizon=24)
    assert fb.method == "trailing_quantile_fallback"
    assert fb.validated_better_than_baseline is False
    assert fb.p50.nunique() == 1
    assert (fb.p95 >= fb.p50).all()


def test_per_hour_spot_cutoff_disables_spot_only_for_expensive_hours():
    idx = pd.date_range("2026-05-01", periods=24, freq="h", tz="UTC")
    pt = pd.Series(np.full(24, 70.0), index=idx)
    ci = pd.DataFrame({"cpu_lower": np.full(24, 40.0), "cpu_upper": np.full(24, 80.0)}, index=idx)

    # Hours 0..11 cheap Spot ($0.05); hours 12..23 spike above economic cutoff ($0.16 >= 0.17*(1-0.25)=0.1275)
    p50_vals = np.array([0.05] * 12 + [0.16] * 12)
    p95_vals = np.array([0.06] * 12 + [0.17] * 12)
    p50_fc = pd.Series(p50_vals, index=idx)
    p95_fc = pd.Series(p95_vals, index=idx)

    cfg = OptimizerConfig(
        instance_type="c5.xlarge",
        region="us-east-1",
        on_demand_price_per_hour=0.17,
        on_demand_source=SourceKind.MANUAL_OVERRIDE,
        current_fleet_size=4,
        target_utilization_pct=70.0,
        min_instances=1,
        max_spot_fraction=0.65,
        min_spot_discount_pct=0.25,
        hysteresis_cpu_pct=0.0,
    )
    sched = build_schedule_from_forecast(
        pt,
        ci,
        last_spot_price=0.05,
        config=cfg,
        spot_price_forecast=p50_fc,
        spot_p95_forecast=p95_fc,
        spot_forecast_method="xgboost_quantile",
    )
    assert (sched["spot_count"].iloc[:12] > 0).all()
    assert (sched["spot_count"].iloc[12:] == 0).all()
    assert (sched["allocation_mode"].iloc[:12] == "mixed_spot_on_demand").all()
    assert (sched["allocation_mode"].iloc[12:] == "economic_cutoff_on_demand").all()
    assert sched["spot_forecast_method"].iloc[0] == "xgboost_quantile"

    from src.cost_optimizer import price_schedule

    summary = summarize_savings(price_schedule(sched, cfg))
    assert summary["economic_cutoff_hours"] == 12
    assert summary["spot_forecast_method"] == "xgboost_quantile"


def test_docker_packaging_configs_are_valid_and_simulation_safe():
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    dockerignore = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))

    assert "FROM node:22-alpine AS frontend-builder" in dockerfile
    assert "FROM python:3.11-slim" in dockerfile
    assert "USER appuser" in dockerfile
    assert "--mock" in dockerfile
    assert "AWS_ACCESS_KEY_ID" not in dockerfile
    assert ".env" in dockerignore
    assert "mlruns/" in dockerignore
    assert "frontend/node_modules/" in dockerignore

    assert "pipeline" in compose["services"]
    assert "dashboard" in compose["services"]
    assert "--mock" in compose["services"]["pipeline"]["command"]
    assert "8000:8000" in compose["services"]["dashboard"]["ports"]
    assert "healthcheck" in compose["services"]["dashboard"]
