"""
Tests for src/mlops/tracking.py (local MLflow experiment tracking).
Run with: pytest tests/test_mlops_tracking.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from src.features.build_features import FEATURE_COLUMNS
from src.mlops.tracking import (
    configure_mlflow,
    list_tracked_runs,
    log_sarimax_run,
    log_xgboost_run,
)
from src.models.xgboost_model import train_xgboost


def test_configure_mlflow_creates_local_experiment(tmp_path):
    mlruns_dir = tmp_path / "mlruns"
    exp_id, uri = configure_mlflow(experiment_name="unit-test-exp", tracking_dir=mlruns_dir)
    assert exp_id
    assert uri.startswith("file:")
    assert mlruns_dir.exists()

    client = MlflowClient(tracking_uri=uri)
    exp = client.get_experiment(exp_id)
    assert exp.name == "unit-test-exp"


def test_log_sarimax_run_logs_params_metrics_and_artifacts(tmp_path):
    mlruns_dir = tmp_path / "mlruns"
    note_file = tmp_path / "summary.txt"
    note_file.write_text("cv evaluation ok", encoding="utf-8")

    spec = {
        "order": (1, 1, 1),
        "seasonal_order": (1, 1, 1, 24),
        "params": np.array([1.0, 2.0, 3.0]),
        "exog_columns": ["is_weekend"],
        "converged": True,
    }
    tracked = log_sarimax_run(
        spec=spec,
        metrics={"cv_mae": 3.04, "test_mae": 2.48, "ignored_none": None},
        run_name="sarimax-test-run",
        experiment_name="sarimax-exp",
        tracking_dir=mlruns_dir,
        params={"cv_folds": 5},
        tags={"role": "champion"},
        extra_artifacts={"reports": note_file},
    )

    client = MlflowClient(tracking_uri=tracked.tracking_uri)
    run = client.get_run(tracked.run_id)
    assert run.data.params["model_type"] == "sarimax"
    assert run.data.params["cv_folds"] == "5"
    assert run.data.params["converged"] == "True"
    assert run.data.metrics["cv_mae"] == 3.04
    assert run.data.metrics["test_mae"] == 2.48
    assert "ignored_none" not in run.data.metrics
    assert run.data.tags["role"] == "champion"

    model_artifacts = {a.path for a in client.list_artifacts(tracked.run_id, path="model")}
    assert "model/sarimax_model_spec.pkl" in model_artifacts
    assert "model/model_metadata.json" in model_artifacts
    report_artifacts = {a.path for a in client.list_artifacts(tracked.run_id, path="reports")}
    assert "reports/summary.txt" in report_artifacts


def test_log_xgboost_run_and_list_tracked_runs(tmp_path):
    mlruns_dir = tmp_path / "mlruns"
    idx = pd.date_range("2026-08-01", periods=220, freq="h", tz="UTC")
    y = pd.Series(50.0 + 10.0 * np.sin(2 * np.pi * idx.hour / 24.0), index=idx)
    model = train_xgboost(y, horizon=24, params={"n_estimators": 10, "max_depth": 3, "random_state": 42})

    tracked = log_xgboost_run(
        model=model,
        feature_columns=FEATURE_COLUMNS,
        metrics={"cv_mae": 2.98, "test_mae": 2.71},
        horizon=24,
        run_name="xgb-challenger-run",
        experiment_name="shared-exp",
        tracking_dir=mlruns_dir,
        tags={"role": "challenger"},
    )

    client = MlflowClient(tracking_uri=tracked.tracking_uri)
    model_artifacts = {a.path for a in client.list_artifacts(tracked.run_id, path="model")}
    assert "model/xgboost_model.json" in model_artifacts
    assert "model/feature_schema.json" in model_artifacts

    runs = list_tracked_runs(experiment_name="shared-exp", tracking_dir=mlruns_dir)
    assert len(runs) == 1
    assert runs[0]["run_id"] == tracked.run_id
    assert runs[0]["params"]["model_type"] == "xgboost"
    assert runs[0]["metrics"]["cv_mae"] == 2.98
