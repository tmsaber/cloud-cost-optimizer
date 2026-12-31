"""
Comprehensive unit and integration tests for src/mlops/lifecycle.py and scheduling configs.
Run with: pytest tests/test_mlops_lifecycle.py -v
"""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest
import yaml

from src.cost_optimizer import DEFAULT_MODEL_PATH, forecast_with_champion
from src.mlops.lifecycle import (
    CandidateEvaluation,
    PromotionGateConfig,
    check_promotion_gates,
    main as lifecycle_main,
    retrain_and_evaluate,
)
from src.mlops.registry import (
    get_active_champion,
    get_version,
    list_versions,
    load_champion_model,
    load_manifest,
    rollback_champion,
)
from src.mlops.tracking import list_tracked_runs
from src.models.xgboost_model import train_xgboost

REPO_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = REPO_ROOT / "data" / "processed" / "cloud_metrics_hourly.csv"


def _candidate(
    model_type="xgboost",
    cv_mae=2.8,
    test_mae=2.4,
    naive_cv_mae=4.0,
    converged=True,
    predictions_valid=True,
    artifact=None,
):
    return CandidateEvaluation(
        model_type=model_type,
        cv_mae=cv_mae,
        cv_rmse=cv_mae + 0.5,
        test_mae=test_mae,
        test_rmse=test_mae + 0.5,
        naive_cv_mae=naive_cv_mae,
        naive_test_mae=naive_cv_mae,
        converged=converged,
        predictions_valid=predictions_valid,
        artifact=artifact,
    )


def test_promotion_gates_enforce_every_criterion():
    cfg = PromotionGateConfig(min_cv_improvement_pct=3.0, max_holdout_regression_pct=0.0)
    champ_cv, champ_test = 3.00, 2.50

    # 1. Passing all gates
    ok, reasons, promo = check_promotion_gates(_candidate(cv_mae=2.85, test_mae=2.45), champ_cv, champ_test, cfg)
    assert ok is True
    assert reasons == []
    assert promo.promote is True

    # 2. SARIMAX non-convergence rejected
    ok, reasons, _ = check_promotion_gates(
        _candidate(model_type="sarimax", cv_mae=2.70, test_mae=2.30, converged=False), champ_cv, champ_test, cfg
    )
    assert ok is False
    assert any("converge" in r.lower() for r in reasons)

    # 3. Non-finite / out-of-bounds predictions rejected
    ok, reasons, _ = check_promotion_gates(
        _candidate(cv_mae=2.70, test_mae=2.30, predictions_valid=False), champ_cv, champ_test, cfg
    )
    assert ok is False
    assert any("non-finite" in r.lower() for r in reasons)

    # 4. Worse than Seasonal-24h Naive rejected
    ok, reasons, _ = check_promotion_gates(
        _candidate(cv_mae=2.70, test_mae=2.30, naive_cv_mae=2.50), champ_cv, champ_test, cfg
    )
    assert ok is False
    assert any("naive" in r.lower() for r in reasons)

    # 5. CV improvement < 3% rejected
    ok, reasons, _ = check_promotion_gates(
        _candidate(cv_mae=2.95, test_mae=2.40), champ_cv, champ_test, cfg
    )
    assert ok is False
    assert any("threshold" in r.lower() for r in reasons)

    # 6. Holdout regression rejected even when CV improves > 3%
    ok, reasons, _ = check_promotion_gates(
        _candidate(cv_mae=2.50, test_mae=2.80), champ_cv, champ_test, cfg
    )
    assert ok is False
    assert any("holdout" in r.lower() for r in reasons)


def test_retrain_promotes_winning_challenger_logs_mlflow_and_supports_rollback(tmp_path):
    if not CSV_PATH.exists() or not DEFAULT_MODEL_PATH.exists():
        pytest.skip("Sample CSV or production model missing.")

    prod_hash_before = hashlib.sha256(DEFAULT_MODEL_PATH.read_bytes()).hexdigest()
    df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"]).iloc[-240:].copy()
    reg_dir = tmp_path / "registry"
    ml_dir = tmp_path / "mlruns"

    # Build a real lightweight XGBoost artifact for the winning challenger
    y = df.set_index("timestamp")["cpu_avg"]
    xgb_art = train_xgboost(y, horizon=24, params={"n_estimators": 10, "max_depth": 3, "random_state": 42})
    sar_art = {
        "order": (1, 1, 1),
        "seasonal_order": (1, 1, 1, 24),
        "params": np.zeros(6),
        "exog_columns": ["is_weekend"],
        "converged": True,
    }

    def fake_sar(y_s, ex_s, cfg):
        # Non-improving -> fails 3% gate
        return _candidate("sarimax", cv_mae=4.90, test_mae=4.90, naive_cv_mae=5.00, artifact=sar_art)

    def fake_xgb(y_s, cfg):
        # Deterministic winning margin (> 3% on CV and better holdout regardless of date seed)
        return _candidate("xgboost", cv_mae=0.50, test_mae=0.50, naive_cv_mae=5.00, artifact=xgb_art)

    cfg = PromotionGateConfig(n_folds=1, sarimax_maxiter=15)
    report = retrain_and_evaluate(
        df,
        gate_cfg=cfg,
        registry_dir=reg_dir,
        tracking_dir=ml_dir,
        experiment_name="lifecycle-test",
        trigger_reason="unit_test_promote",
        candidate_sarimax_evaluator=fake_sar,
        candidate_xgb_evaluator=fake_xgb,
    )

    assert report.status == "promoted"
    assert report.champion_before == "v0001"
    assert report.champion_after == "v0003"
    assert get_active_champion(reg_dir).version_id == "v0003"
    assert get_version("v0001", reg_dir).status == "archived"
    assert get_version("v0002", reg_dir).status == "rejected"
    assert "rejection_reasons" in get_version("v0002", reg_dir).metadata

    # MLflow logged Champion + 2 Candidates
    runs = list_tracked_runs(experiment_name="lifecycle-test", tracking_dir=ml_dir)
    assert len(runs) == 3

    # Active XGBoost champion forecasts cleanly via unified adapter
    champ_entry, champ_art = load_champion_model(reg_dir)
    pt, ci = forecast_with_champion(
        df.set_index("timestamp"),
        model_type=champ_entry.model_type,
        artifact=champ_art,
        horizon=24,
        metrics=champ_entry.metrics,
    )
    assert len(pt) == 24
    assert (ci["cpu_lower"] <= pt).all()
    assert (pt <= ci["cpu_upper"]).all()

    # Safe rollback back to v0001
    restored = rollback_champion(reason="Post-promotion rollback test", registry_dir=reg_dir)
    assert restored.version_id == "v0001"
    assert get_version("v0003", reg_dir).status == "rolled_back"
    assert len(list_versions(reg_dir)) == 3
    assert hashlib.sha256(DEFAULT_MODEL_PATH.read_bytes()).hexdigest() == prod_hash_before


def test_retrain_rejected_and_failed_preserve_active_champion(tmp_path):
    if not CSV_PATH.exists() or not DEFAULT_MODEL_PATH.exists():
        pytest.skip("Sample CSV or production model missing.")

    df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"]).iloc[-240:].copy()
    reg_dir = tmp_path / "registry"
    ml_dir = tmp_path / "mlruns"

    y = df.set_index("timestamp")["cpu_avg"]
    xgb_art = train_xgboost(y, horizon=24, params={"n_estimators": 10, "max_depth": 3, "random_state": 42})
    sar_art = {
        "order": (1, 1, 1),
        "seasonal_order": (1, 1, 1, 24),
        "params": np.zeros(6),
        "exog_columns": ["is_weekend"],
        "converged": True,
    }

    # Both candidates fail threshold -> champion v0001 preserved
    report_keep = retrain_and_evaluate(
        df,
        gate_cfg=PromotionGateConfig(n_folds=1, sarimax_maxiter=15),
        registry_dir=reg_dir,
        tracking_dir=ml_dir,
        candidate_sarimax_evaluator=lambda y_s, ex_s, c: _candidate("sarimax", cv_mae=9.9, test_mae=9.9, artifact=sar_art),
        candidate_xgb_evaluator=lambda y_s, c: _candidate("xgboost", cv_mae=9.8, test_mae=9.8, artifact=xgb_art),
    )
    assert report_keep.status == "kept_champion"
    assert report_keep.champion_after == "v0001"
    assert get_active_champion(reg_dir).version_id == "v0001"

    # Training failure (insufficient history) -> logged in audit history, champion preserved
    short_df = df.iloc[:48].copy()
    report_fail = retrain_and_evaluate(
        short_df,
        gate_cfg=PromotionGateConfig(n_folds=1),
        registry_dir=reg_dir,
        tracking_dir=ml_dir,
    )
    assert report_fail.status == "failed"
    assert report_fail.champion_after == "v0001"
    assert get_active_champion(reg_dir).version_id == "v0001"
    manifest = load_manifest(reg_dir)
    assert manifest["history"][-1]["action"] == "retrain_failed"


def test_scheduling_workflow_and_powershell_runner_config():
    wf_path = REPO_ROOT / ".github" / "workflows" / "daily_forecast.yml"
    ps1_path = REPO_ROOT / "scripts" / "run_daily.ps1"
    assert wf_path.exists()
    assert ps1_path.exists()

    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    # PyYAML parses `on:` key as boolean True when unquoted
    on_block = wf.get("on", wf.get(True))
    assert "schedule" in on_block
    assert "workflow_dispatch" in on_block

    steps_text = "\n".join(s.get("run", "") for s in wf["jobs"]["daily-forecast"]["steps"])
    assert "--mock" in steps_text
    assert "src.data.contract" in steps_text
    assert "src.pipeline.daily_pipeline" in steps_text
    assert "AWS_ACCESS_KEY_ID" not in wf_path.read_text(encoding="utf-8")

    ps1_text = ps1_path.read_text(encoding="utf-8")
    assert "ingest_aws_data.py" in ps1_text
    assert "--mock" in ps1_text
    assert "src.pipeline.daily_pipeline" in ps1_text
    assert lifecycle_main(["status"]) == 0


def test_frozen_champion_filter_and_warm_start_sarimax_candidate(tmp_path):
    if not CSV_PATH.exists() or not DEFAULT_MODEL_PATH.exists():
        pytest.skip("Sample CSV or production model missing.")

    from src.mlops.lifecycle import (
        DEFAULT_SARIMAX_ORDER,
        DEFAULT_SARIMAX_SEASONAL_ORDER,
        _evaluate_existing_champion,
        _evaluate_sarimax_candidate,
    )
    from src.mlops.registry import init_registry

    df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"]).iloc[-240:].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    indexed = df.set_index("timestamp").sort_index()
    indexed.index.freq = "h"
    y = indexed["cpu_avg"]
    exog = indexed[["is_weekend"]]

    reg_dir = tmp_path / "registry"
    init_registry(registry_dir=reg_dir, seed_model_path=DEFAULT_MODEL_PATH)
    champ_entry, champ_art = load_champion_model(reg_dir)

    cfg = PromotionGateConfig(n_folds=1, sarimax_maxiter=15)
    champ_eval = _evaluate_existing_champion(champ_entry, champ_art, y, exog, cfg)
    assert champ_eval.metadata.get("evaluated_via") == "frozen_filter"
    assert champ_eval.predictions_valid is True

    cand_eval = _evaluate_sarimax_candidate(
        y,
        exog,
        DEFAULT_SARIMAX_ORDER,
        DEFAULT_SARIMAX_SEASONAL_ORDER,
        cfg,
        initial_start_params=np.asarray(champ_art["params"], dtype=float),
    )
    assert cand_eval.metadata.get("warm_started") is True
    assert cand_eval.predictions_valid is True
    assert isinstance(cand_eval.artifact["params"], np.ndarray)
