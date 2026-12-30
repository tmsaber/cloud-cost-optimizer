"""
Tests for src/pipeline/daily_pipeline.py (backfill tracking, model load/fit, schedule output).
Run with: pytest tests/test_daily_pipeline.py -v
"""
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest

from src.cost_optimizer import DEFAULT_MODEL_PATH, OptimizerConfig
from src.mlops.registry import get_active_champion, load_manifest
from src.pipeline import daily_pipeline
from src.pipeline.daily_pipeline import (
    backfill_predictions,
    forecast,
    get_production_model,
    save_predictions,
    save_schedule,
    validate,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = REPO_ROOT / "data" / "processed" / "cloud_metrics_hourly.csv"


def test_backfill_predictions_computes_errors(tmp_path):
    idx = pd.date_range("2026-09-01", periods=10, freq="h", tz="UTC")
    history = pd.DataFrame(
        {
            "timestamp": idx,
            "cpu_avg": [40.0 + i for i in range(10)],
        }
    )

    pred_file = tmp_path / "forecast_2026-09-01.csv"
    pd.DataFrame(
        {
            "forecast_id": ["f1", "f2", "f3"],
            "forecast_created_at": ["2026-08-31T23:00:00+00:00"] * 3,
            "target_timestamp": [idx[0], idx[1], idx[-1] + pd.Timedelta(hours=5)],
            "predicted_value": [38.0, 44.0, 50.0],
            "lower_bound": [30.0, 36.0, 42.0],
            "upper_bound": [46.0, 52.0, 58.0],
            "model_name": ["sarimax"] * 3,
            "model_version": ["(1, 1, 1)x(1, 1, 1, 24)"] * 3,
            "actual_value": [pd.NA, pd.NA, pd.NA],
            "error": [pd.NA, pd.NA, pd.NA],
            "absolute_error": [pd.NA, pd.NA, pd.NA],
            "percentage_error": [pd.NA, pd.NA, pd.NA],
        }
    ).to_csv(pred_file, index=False)

    stats = backfill_predictions(history, predictions_dir=tmp_path)
    assert stats["files_checked"] == 1
    assert stats["rows_backfilled"] == 2
    assert stats["evaluated_rows"] == 2
    # Row 0: actual=40, pred=38 -> abs_err=2; Row 1: actual=41, pred=44 -> abs_err=3 => MAE=2.5
    assert stats["rolling_mae"] == pytest.approx(2.5)

    updated = pd.read_csv(pred_file)
    assert updated.loc[0, "actual_value"] == pytest.approx(40.0)
    assert updated.loc[0, "error"] == pytest.approx(2.0)
    assert updated.loc[1, "error"] == pytest.approx(-3.0)
    assert pd.isna(updated.loc[2, "actual_value"])


def test_pipeline_forecast_and_schedule_in_tmp_dir(tmp_path):
    if not CSV_PATH.exists():
        pytest.skip("Sample CSV missing.")

    history = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
    validate(history)

    model_path = REPO_ROOT / "models" / "production" / "sarimax_cpu_model.pkl"
    res, spec = get_production_model(history, refit=not model_path.exists(), model_path=model_path)
    preds = forecast(res, history, horizon=24)
    assert len(preds) == 24

    f_path = save_predictions(
        preds, spec["order"], spec["seasonal_order"], predictions_dir=tmp_path, run_date="2026-09-21"
    )
    s_path, priced, summary = save_schedule(
        history, preds, OptimizerConfig(), predictions_dir=tmp_path, run_date="2026-09-21"
    )
    assert f_path.exists()
    assert s_path.exists()
    assert len(priced) == 24
    assert summary["horizon_hours"] == 24


def _write_stale_csv(path: Path) -> None:
    idx = pd.date_range("2026-01-01", periods=48, freq="h", tz="UTC")
    pd.DataFrame(
        {
            "timestamp": idx,
            "cpu_avg": [45.0] * 48,
            "cpu_max": [55.0] * 48,
            "spot_price_avg": [0.07] * 48,
            "spot_price_max": [0.08] * 48,
            "hour_of_day": idx.hour,
            "day_of_week": idx.dayofweek,
            "is_weekend": (idx.dayofweek >= 5).astype(int),
        }
    ).to_csv(path, index=False)


def test_daily_pipeline_stale_fails_without_writing(tmp_path, monkeypatch):
    stale_csv = tmp_path / "stale.csv"
    _write_stale_csv(stale_csv)
    pred_dir = tmp_path / "preds"
    monkeypatch.setattr(daily_pipeline, "CSV_PATH", stale_csv)
    monkeypatch.setattr(daily_pipeline, "PREDICTIONS_DIR", pred_dir)

    rc = daily_pipeline.main(["--skip-ingest", "--max-data-age-hours", "6"])
    assert rc != 0
    assert not pred_dir.exists() or list(pred_dir.glob("*")) == []


def test_daily_pipeline_allow_stale_warns_and_writes_data_end_timestamp(tmp_path, monkeypatch, caplog):
    if not CSV_PATH.exists():
        pytest.skip("Sample CSV missing.")

    stale_csv = tmp_path / "stale.csv"
    df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
    # Shift sample CSV back by 30 days so it's valid for SARIMAX fitting yet stale vs wall clock
    df["timestamp"] = df["timestamp"] - pd.Timedelta(days=30)
    df.to_csv(stale_csv, index=False)

    pred_dir = tmp_path / "preds"
    monkeypatch.setattr(daily_pipeline, "CSV_PATH", stale_csv)
    monkeypatch.setattr(daily_pipeline, "PREDICTIONS_DIR", pred_dir)

    with caplog.at_level(logging.WARNING):
        rc = daily_pipeline.main(["--skip-ingest", "--max-data-age-hours", "6", "--allow-stale"])

    assert rc == 0
    assert any("STALE DATA OVERRIDE" in rec.message for rec in caplog.records)

    f_files = list(pred_dir.glob("forecast_*.csv"))
    s_files = list(pred_dir.glob("schedule_*.csv"))
    assert len(f_files) == 1
    assert len(s_files) == 1
    f_df = pd.read_csv(f_files[0])
    s_df = pd.read_csv(s_files[0])
    assert "data_end_timestamp" in f_df.columns
    assert "data_end_timestamp" in s_df.columns
    assert {"cpu_source", "spot_source", "on_demand_source", "is_simulated", "allocation_mode"}.issubset(s_df.columns)
    assert f_df["data_end_timestamp"].notna().all()
    assert s_df["data_end_timestamp"].notna().all()
    assert "champion_version" in f_df.columns
    assert "champion_version" in s_df.columns


def test_daily_pipeline_mae_drift_triggers_lifecycle_and_preserves_champion_on_rejection(
    tmp_path, monkeypatch
):
    if not CSV_PATH.exists() or not DEFAULT_MODEL_PATH.exists():
        pytest.skip("Sample CSV or production model missing.")

    import hashlib

    prod_hash_before = hashlib.sha256(DEFAULT_MODEL_PATH.read_bytes()).hexdigest()

    df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
    csv_copy = tmp_path / "cloud_metrics_hourly.csv"
    df.to_csv(csv_copy, index=False)

    pred_dir = tmp_path / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)
    # Create prior prediction file with large MAE (25.0 > 8.0 threshold) to trigger drift retraining
    sample_ts = df["timestamp"].iloc[-10:-6]
    pd.DataFrame(
        {
            "forecast_id": [f"f-{i}" for i in range(4)],
            "forecast_created_at": ["2026-09-20T00:00:00+00:00"] * 4,
            "target_timestamp": sample_ts,
            "predicted_value": [99.0, 99.0, 99.0, 99.0],
            "lower_bound": [90.0] * 4,
            "upper_bound": [100.0] * 4,
            "model_name": ["sarimax"] * 4,
            "model_version": ["(1, 1, 1)x(1, 1, 1, 24)"] * 4,
            "actual_value": [pd.NA] * 4,
            "error": [pd.NA] * 4,
            "absolute_error": [pd.NA] * 4,
            "percentage_error": [pd.NA] * 4,
        }
    ).to_csv(pred_dir / "forecast_prior.csv", index=False)

    reg_dir = tmp_path / "registry"
    ml_dir = tmp_path / "mlruns"
    monkeypatch.setattr(daily_pipeline, "CSV_PATH", csv_copy)
    monkeypatch.setattr(daily_pipeline, "PREDICTIONS_DIR", pred_dir)
    monkeypatch.setattr(daily_pipeline, "REGISTRY_DIR", reg_dir)
    monkeypatch.setattr(daily_pipeline, "MLRUNS_DIR", ml_dir)

    called = {}

    def _mock_retrain(history, registry_dir, tracking_dir, seed_model_path, trigger_reason):
        from src.mlops.lifecycle import LifecycleReport

        called["trigger_reason"] = trigger_reason
        return LifecycleReport(
            champion_before="v0001",
            champion_after="v0001",
            promoted_version=None,
            status="kept_champion",
        )

    monkeypatch.setattr(daily_pipeline, "retrain_and_evaluate", _mock_retrain)

    rc = daily_pipeline.main(
        ["--skip-ingest", "--allow-stale", "--drift-mae-threshold", "8.0"]
    )
    assert rc == 0
    assert "mae_drift" in called["trigger_reason"]
    assert get_active_champion(reg_dir).version_id == "v0001"
    assert hashlib.sha256(DEFAULT_MODEL_PATH.read_bytes()).hexdigest() == prod_hash_before


def test_daily_pipeline_statistical_ks_psi_drift_triggers_retraining(tmp_path, monkeypatch):
    if not CSV_PATH.exists() or not DEFAULT_MODEL_PATH.exists():
        pytest.skip("Sample CSV or production model missing.")

    df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
    # Shift last 168h upward so KS/PSI clearly exceed thresholds without any backfill MAE breach
    df.loc[df.index[-168:], "cpu_avg"] = 95.0
    csv_copy = tmp_path / "cloud_metrics_hourly.csv"
    df.to_csv(csv_copy, index=False)

    pred_dir = tmp_path / "preds"
    reg_dir = tmp_path / "registry"
    ml_dir = tmp_path / "mlruns"
    monkeypatch.setattr(daily_pipeline, "CSV_PATH", csv_copy)
    monkeypatch.setattr(daily_pipeline, "PREDICTIONS_DIR", pred_dir)
    monkeypatch.setattr(daily_pipeline, "REGISTRY_DIR", reg_dir)
    monkeypatch.setattr(daily_pipeline, "MLRUNS_DIR", ml_dir)

    called = {}

    def _mock_retrain(history, registry_dir, tracking_dir, seed_model_path, trigger_reason):
        from src.mlops.lifecycle import LifecycleReport

        called["trigger_reason"] = trigger_reason
        return LifecycleReport(
            champion_before="v0001",
            champion_after="v0001",
            promoted_version=None,
            status="kept_champion",
        )

    monkeypatch.setattr(daily_pipeline, "retrain_and_evaluate", _mock_retrain)

    rc = daily_pipeline.main(["--skip-ingest", "--allow-stale"])
    assert rc == 0
    assert "statistical_drift" in called["trigger_reason"]
    assert "cpu_psi" in called["trigger_reason"]
