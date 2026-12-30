"""
lifecycle.py

End-to-end MLOps Champion/Challenger evaluation, strict promotion gating,
MLflow tracking, versioned registration, and rollback CLI.

Strict promotion policy (never promotes on training metrics alone):
  1. Input data passes `validate_contract()` and `assert_no_leakage()`.
  2. History satisfies minimum length (`>= min_history_hours`).
  3. Candidate SARIMAX convergence (`converged == True`) and finite forecasts in `[0, 100]`.
  4. Out-of-sample walk-forward CV MAE beats Seasonal-24h Naive (`cv_mae < naive_cv_mae`).
  5. Out-of-sample CV MAE improves over current Champion by `>= min_cv_improvement_pct`
     via `src.models.champion_challenger.evaluate_promotion()`.
  6. Untouched 24h holdout test MAE does not regress beyond `max_holdout_regression_pct`
     (default `0.0%`, i.e., `candidate_test_mae <= champion_test_mae`).

CLI usage:
    python -m src.mlops.lifecycle status
    python -m src.mlops.lifecycle retrain
    python -m src.mlops.lifecycle rollback [--version v0001] [--reason "..."]
"""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error, mean_squared_error

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cost_optimizer import DEFAULT_MODEL_PATH  # noqa: E402
from src.data.contract import assert_no_leakage, validate_contract  # noqa: E402
from src.features.build_features import FEATURE_COLUMNS, MAX_LOOKBACK  # noqa: E402
from src.mlops.registry import (  # noqa: E402
    DEFAULT_REGISTRY_DIR,
    RegisteredModelVersion,
    get_active_champion,
    init_registry,
    list_versions,
    load_champion_model,
    load_manifest,
    record_lifecycle_event,
    record_version_decision,
    register_model_version,
    rollback_champion,
    set_active_champion,
)
from src.mlops.tracking import (  # noqa: E402
    DEFAULT_EXPERIMENT_NAME,
    DEFAULT_MLRUNS_DIR,
    log_sarimax_run,
    log_xgboost_run,
)
from src.models.champion_challenger import ChampionChallengerResult, evaluate_promotion  # noqa: E402
from src.models.xgboost_model import forecast_xgboost, train_xgboost  # noqa: E402

log = logging.getLogger("mlops.lifecycle")

DEFAULT_SARIMAX_ORDER = (1, 1, 1)
DEFAULT_SARIMAX_SEASONAL_ORDER = (1, 1, 1, 24)
PRODUCTION_EXOG_COLUMNS = ["is_weekend"]


@dataclass(frozen=True)
class PromotionGateConfig:
    min_cv_improvement_pct: float = 3.0
    max_holdout_regression_pct: float = 0.0
    require_beat_naive: bool = True
    require_sarimax_convergence: bool = True
    min_history_hours: int = MAX_LOOKBACK + 24
    n_folds: int = 5
    horizon: int = 24
    sarimax_maxiter: int = 200
    xgb_params: dict[str, Any] | None = None


@dataclass
class CandidateEvaluation:
    model_type: str
    cv_mae: float
    cv_rmse: float
    test_mae: float
    test_rmse: float
    naive_cv_mae: float
    naive_test_mae: float
    converged: bool
    predictions_valid: bool
    artifact: Any
    metadata: dict[str, Any] = field(default_factory=dict)
    mlflow_run_id: str | None = None
    registered_version: RegisteredModelVersion | None = None
    passed_gates: bool = False
    rejection_reasons: list[str] = field(default_factory=list)
    promotion_result: ChampionChallengerResult | None = None


@dataclass
class LifecycleReport:
    champion_before: str
    champion_after: str
    promoted_version: str | None
    status: str  # "promoted" | "kept_champion" | "failed"
    evaluations: list[CandidateEvaluation] = field(default_factory=list)
    error: str | None = None


def _compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> tuple[float, float]:
    mae = float(mean_absolute_error(actual, predicted))
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    return mae, rmse


def _valid_predictions(arr: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(arr)) and np.all((arr >= 0.0) & (arr <= 100.0)))


def _seasonal_naive_24h(train_y: pd.Series, horizon: int) -> np.ndarray:
    day_pattern = train_y.iloc[-24:].values
    return np.resize(day_pattern, horizon)


def _fit_sarimax_with_warm_start(
    mod: sm.tsa.statespace.SARIMAX,
    maxiter: int,
    start_params: np.ndarray | None = None,
):
    """Fits SARIMAX using `start_params` when compatible, falling back to cold start."""
    if start_params is not None and len(start_params) == len(mod.param_names):
        try:
            res = mod.fit(start_params=start_params, disp=False, maxiter=maxiter)
            if np.all(np.isfinite(res.params.values)):
                return res
        except Exception:
            pass
    return mod.fit(disp=False, maxiter=maxiter)


def _evaluate_sarimax_candidate(
    y: pd.Series,
    exog: pd.DataFrame,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    gate_cfg: PromotionGateConfig,
    initial_start_params: np.ndarray | None = None,
) -> CandidateEvaluation:
    horizon = gate_cfg.horizon
    test_start = len(y) - horizon
    cv_y, cv_exog = y.iloc[:test_start], exog.iloc[:test_start]
    test_y, test_exog = y.iloc[test_start:], exog.iloc[test_start:]

    max_folds = max(1, (len(cv_y) - (MAX_LOOKBACK + horizon)) // horizon)
    actual_folds = min(gate_cfg.n_folds, max_folds)
    fold_ends = [len(cv_y) - horizon * (actual_folds - 1 - i) for i in range(actual_folds)]

    naive_cv_maes, cv_maes, cv_rmses = [], [], []
    all_valid = True
    all_converged = True
    current_start = (
        np.asarray(initial_start_params, dtype=float)
        if initial_start_params is not None
        else None
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for val_end in fold_ends:
            val_start = val_end - horizon
            tr_y, va_y = cv_y.iloc[:val_start], cv_y.iloc[val_start:val_end]
            tr_exog, va_exog = cv_exog.iloc[:val_start], cv_exog.iloc[val_start:val_end]

            naive_pred = _seasonal_naive_24h(tr_y, horizon)
            naive_cv_maes.append(mean_absolute_error(va_y.values, naive_pred))

            mod = sm.tsa.statespace.SARIMAX(
                tr_y,
                exog=tr_exog,
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            res = _fit_sarimax_with_warm_start(
                mod,
                maxiter=gate_cfg.sarimax_maxiter,
                start_params=current_start,
            )
            fold_converged = bool(res.mle_retvals.get("converged", False))
            all_converged = all_converged and fold_converged
            if fold_converged and np.all(np.isfinite(res.params.values)):
                current_start = np.asarray(res.params.values, dtype=float)
            raw_pred = res.get_forecast(steps=horizon, exog=va_exog).predicted_mean.values
            pred = np.clip(raw_pred, 0.0, 100.0)
            all_valid = all_valid and bool(np.all(np.isfinite(raw_pred)))
            mae, rmse = _compute_metrics(va_y.values, pred)
            cv_maes.append(mae)
            cv_rmses.append(rmse)

        # Untouched holdout test fit on full CV pool
        naive_test_pred = _seasonal_naive_24h(cv_y, horizon)
        naive_test_mae = float(mean_absolute_error(test_y.values, naive_test_pred))

        test_mod = sm.tsa.statespace.SARIMAX(
            cv_y,
            exog=cv_exog,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        test_res = _fit_sarimax_with_warm_start(
            test_mod,
            maxiter=gate_cfg.sarimax_maxiter,
            start_params=current_start,
        )
        if bool(test_res.mle_retvals.get("converged", False)) and np.all(np.isfinite(test_res.params.values)):
            current_start = np.asarray(test_res.params.values, dtype=float)
        raw_test_pred = test_res.get_forecast(steps=horizon, exog=test_exog).predicted_mean.values
        test_pred = np.clip(raw_test_pred, 0.0, 100.0)
        all_valid = all_valid and _valid_predictions(test_pred) and bool(np.all(np.isfinite(raw_test_pred)))
        test_mae, test_rmse = _compute_metrics(test_y.values, test_pred)

        # Full-history artifact (saved only after out-of-sample evaluation completes)
        final_mod = sm.tsa.statespace.SARIMAX(
            y,
            exog=exog,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        final_res = _fit_sarimax_with_warm_start(
            final_mod,
            maxiter=gate_cfg.sarimax_maxiter,
            start_params=current_start,
        )
        final_converged = bool(final_res.mle_retvals.get("converged", False))

    spec = {
        "order": order,
        "seasonal_order": seasonal_order,
        "params": final_res.params.values,
        "exog_columns": list(exog.columns),
        "converged": final_converged,
    }
    return CandidateEvaluation(
        model_type="sarimax",
        cv_mae=round(float(np.mean(cv_maes)), 4),
        cv_rmse=round(float(np.mean(cv_rmses)), 4),
        test_mae=round(test_mae, 4),
        test_rmse=round(test_rmse, 4),
        naive_cv_mae=round(float(np.mean(naive_cv_maes)), 4),
        naive_test_mae=round(naive_test_mae, 4),
        converged=all_converged and final_converged,
        predictions_valid=all_valid,
        artifact=spec,
        metadata={
            "order": list(order),
            "seasonal_order": list(seasonal_order),
            "exog_columns": list(exog.columns),
            "n_folds": actual_folds,
            "warm_started": initial_start_params is not None,
            "data_end_timestamp": str(y.index.max()),
        },
    )


def _evaluate_xgboost_candidate(
    y: pd.Series,
    gate_cfg: PromotionGateConfig,
) -> CandidateEvaluation:
    horizon = gate_cfg.horizon
    test_start = len(y) - horizon
    cv_y = y.iloc[:test_start]
    test_y = y.iloc[test_start:]

    max_folds = max(1, (len(cv_y) - (MAX_LOOKBACK + horizon)) // horizon)
    actual_folds = min(gate_cfg.n_folds, max_folds)
    fold_ends = [len(cv_y) - horizon * (actual_folds - 1 - i) for i in range(actual_folds)]

    naive_cv_maes, cv_maes, cv_rmses = [], [], []
    all_valid = True

    for val_end in fold_ends:
        val_start = val_end - horizon
        tr_y, va_y = cv_y.iloc[:val_start], cv_y.iloc[val_start:val_end]

        naive_pred = _seasonal_naive_24h(tr_y, horizon)
        naive_cv_maes.append(mean_absolute_error(va_y.values, naive_pred))

        model = train_xgboost(tr_y, horizon=horizon, params=gate_cfg.xgb_params)
        pred = forecast_xgboost(model, tr_y, horizon=horizon).values
        all_valid = all_valid and _valid_predictions(pred)
        mae, rmse = _compute_metrics(va_y.values, pred)
        cv_maes.append(mae)
        cv_rmses.append(rmse)

    naive_test_pred = _seasonal_naive_24h(cv_y, horizon)
    naive_test_mae = float(mean_absolute_error(test_y.values, naive_test_pred))

    test_model = train_xgboost(cv_y, horizon=horizon, params=gate_cfg.xgb_params)
    test_pred = forecast_xgboost(test_model, cv_y, horizon=horizon).values
    all_valid = all_valid and _valid_predictions(test_pred)
    test_mae, test_rmse = _compute_metrics(test_y.values, test_pred)

    final_model = train_xgboost(y, horizon=horizon, params=gate_cfg.xgb_params)
    return CandidateEvaluation(
        model_type="xgboost",
        cv_mae=round(float(np.mean(cv_maes)), 4),
        cv_rmse=round(float(np.mean(cv_rmses)), 4),
        test_mae=round(test_mae, 4),
        test_rmse=round(test_rmse, 4),
        naive_cv_mae=round(float(np.mean(naive_cv_maes)), 4),
        naive_test_mae=round(naive_test_mae, 4),
        converged=True,
        predictions_valid=all_valid,
        artifact=final_model,
        metadata={
            "horizon": horizon,
            "feature_columns": list(FEATURE_COLUMNS),
            "n_folds": actual_folds,
            "data_end_timestamp": str(y.index.max()),
        },
    )


def _evaluate_frozen_sarimax_champion(
    y: pd.Series,
    exog: pd.DataFrame,
    champion_artifact: dict[str, Any],
    gate_cfg: PromotionGateConfig,
) -> CandidateEvaluation | None:
    """Evaluates frozen Champion SARIMAX parameters via state-space `.filter(params)`."""
    params = champion_artifact.get("params")
    if params is None:
        return None
    params_arr = np.asarray(params, dtype=float)
    order = tuple(champion_artifact["order"])
    seasonal_order = tuple(champion_artifact["seasonal_order"])

    horizon = gate_cfg.horizon
    test_start = len(y) - horizon
    cv_y, cv_exog = y.iloc[:test_start], exog.iloc[:test_start]
    test_y, test_exog = y.iloc[test_start:], exog.iloc[test_start:]

    max_folds = max(1, (len(cv_y) - (MAX_LOOKBACK + horizon)) // horizon)
    actual_folds = min(gate_cfg.n_folds, max_folds)
    fold_ends = [len(cv_y) - horizon * (actual_folds - 1 - i) for i in range(actual_folds)]

    naive_cv_maes, cv_maes, cv_rmses = [], [], []
    all_valid = True

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for val_end in fold_ends:
                val_start = val_end - horizon
                tr_y, va_y = cv_y.iloc[:val_start], cv_y.iloc[val_start:val_end]
                tr_exog, va_exog = cv_exog.iloc[:val_start], cv_exog.iloc[val_start:val_end]

                naive_pred = _seasonal_naive_24h(tr_y, horizon)
                naive_cv_maes.append(mean_absolute_error(va_y.values, naive_pred))

                mod = sm.tsa.statespace.SARIMAX(
                    tr_y,
                    exog=tr_exog,
                    order=order,
                    seasonal_order=seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                if len(params_arr) != len(mod.param_names):
                    return None
                res = mod.filter(params_arr)
                raw_pred = res.get_forecast(steps=horizon, exog=va_exog).predicted_mean.values
                pred = np.clip(raw_pred, 0.0, 100.0)
                all_valid = all_valid and bool(np.all(np.isfinite(raw_pred)))
                mae, rmse = _compute_metrics(va_y.values, pred)
                cv_maes.append(mae)
                cv_rmses.append(rmse)

            naive_test_pred = _seasonal_naive_24h(cv_y, horizon)
            naive_test_mae = float(mean_absolute_error(test_y.values, naive_test_pred))
            test_mod = sm.tsa.statespace.SARIMAX(
                cv_y,
                exog=cv_exog,
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            test_res = test_mod.filter(params_arr)
            raw_test_pred = test_res.get_forecast(steps=horizon, exog=test_exog).predicted_mean.values
            test_pred = np.clip(raw_test_pred, 0.0, 100.0)
            all_valid = all_valid and _valid_predictions(test_pred) and bool(np.all(np.isfinite(raw_test_pred)))
            test_mae, test_rmse = _compute_metrics(test_y.values, test_pred)
    except Exception:
        return None

    return CandidateEvaluation(
        model_type="sarimax",
        cv_mae=round(float(np.mean(cv_maes)), 4),
        cv_rmse=round(float(np.mean(cv_rmses)), 4),
        test_mae=round(test_mae, 4),
        test_rmse=round(test_rmse, 4),
        naive_cv_mae=round(float(np.mean(naive_cv_maes)), 4),
        naive_test_mae=round(naive_test_mae, 4),
        converged=bool(champion_artifact.get("converged", True)),
        predictions_valid=all_valid,
        artifact=champion_artifact,
        metadata={
            "order": list(order),
            "seasonal_order": list(seasonal_order),
            "exog_columns": list(exog.columns),
            "n_folds": actual_folds,
            "evaluated_via": "frozen_filter",
            "data_end_timestamp": str(y.index.max()),
        },
    )


def _evaluate_existing_champion(
    champion_entry: RegisteredModelVersion,
    champion_artifact: Any,
    y: pd.Series,
    exog: pd.DataFrame,
    gate_cfg: PromotionGateConfig,
) -> CandidateEvaluation:
    """Evaluates the current champion model family on the exact same CV & test splits."""
    if champion_entry.model_type == "sarimax":
        frozen = _evaluate_frozen_sarimax_champion(y, exog, champion_artifact, gate_cfg)
        if frozen is not None:
            return frozen
        order = tuple(champion_artifact["order"])
        seasonal_order = tuple(champion_artifact["seasonal_order"])
        return _evaluate_sarimax_candidate(y, exog, order, seasonal_order, gate_cfg)
    if champion_entry.model_type == "xgboost":
        params = champion_artifact.get_params() if hasattr(champion_artifact, "get_params") else gate_cfg.xgb_params
        cfg = PromotionGateConfig(
            min_cv_improvement_pct=gate_cfg.min_cv_improvement_pct,
            max_holdout_regression_pct=gate_cfg.max_holdout_regression_pct,
            require_beat_naive=gate_cfg.require_beat_naive,
            require_sarimax_convergence=gate_cfg.require_sarimax_convergence,
            min_history_hours=gate_cfg.min_history_hours,
            n_folds=gate_cfg.n_folds,
            horizon=gate_cfg.horizon,
            sarimax_maxiter=gate_cfg.sarimax_maxiter,
            xgb_params=params,
        )
        return _evaluate_xgboost_candidate(y, cfg)
    raise ValueError(f"Unsupported champion model_type {champion_entry.model_type!r}")


def check_promotion_gates(
    candidate: CandidateEvaluation,
    champion_cv_mae: float,
    champion_test_mae: float,
    gate_cfg: PromotionGateConfig,
) -> tuple[bool, list[str], ChampionChallengerResult]:
    """
    Applies all strict out-of-sample promotion gates. Never uses training metrics.
    """
    reasons: list[str] = []

    if gate_cfg.require_sarimax_convergence and candidate.model_type == "sarimax" and not candidate.converged:
        reasons.append("SARIMAX optimization failed to converge.")

    if not candidate.predictions_valid:
        reasons.append("Candidate produced non-finite or out-of-bounds [0, 100] predictions.")

    if gate_cfg.require_beat_naive and candidate.cv_mae >= candidate.naive_cv_mae:
        reasons.append(
            f"CV MAE ({candidate.cv_mae:.3f}) did not beat Seasonal-24h Naive ({candidate.naive_cv_mae:.3f})."
        )

    promo = evaluate_promotion(
        champion_mae=champion_cv_mae,
        challenger_mae=candidate.cv_mae,
        threshold_pct=gate_cfg.min_cv_improvement_pct,
    )
    if not promo.promote:
        reasons.append(
            f"CV MAE improvement ({promo.improvement_pct:+.2f}%) below required "
            f"{gate_cfg.min_cv_improvement_pct:.1f}% threshold."
        )

    max_allowed_test = champion_test_mae * (1.0 + gate_cfg.max_holdout_regression_pct / 100.0)
    if candidate.test_mae > max_allowed_test:
        reasons.append(
            f"Holdout 24h test MAE regressed ({candidate.test_mae:.3f} > allowed {max_allowed_test:.3f})."
        )

    return len(reasons) == 0, reasons, promo


def retrain_and_evaluate(
    history: pd.DataFrame,
    gate_cfg: PromotionGateConfig | None = None,
    registry_dir: Path | str | None = None,
    tracking_dir: Path | str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    seed_model_path: Path | str | None = None,
    trigger_reason: str = "manual_retrain",
    candidate_sarimax_evaluator=None,
    candidate_xgb_evaluator=None,
) -> LifecycleReport:
    """
    Executes the full Champion/Challenger retraining lifecycle:
      - Ensures registry is initialized (seeding v0001 from production SARIMAX).
      - Validates data contract & forecast-time leakage rules.
      - Evaluates current Champion, Candidate SARIMAX, and Challenger XGBoost
        on identical chronological walk-forward CV + untouched 24h holdout splits.
      - Logs runs to local MLflow & registers all candidates immutably.
      - Promotes ONLY if all strict out-of-sample gates pass; otherwise rejects
        with explicit reasons and preserves the active Champion.
    """
    cfg = gate_cfg or PromotionGateConfig()
    reg_dir = Path(registry_dir) if registry_dir is not None else DEFAULT_REGISTRY_DIR
    ml_dir = Path(tracking_dir) if tracking_dir is not None else DEFAULT_MLRUNS_DIR
    seed_path = Path(seed_model_path) if seed_model_path is not None else DEFAULT_MODEL_PATH

    init_registry(registry_dir=reg_dir, seed_model_path=seed_path)
    champion_entry, champion_artifact = load_champion_model(registry_dir=reg_dir)

    try:
        contract_res = validate_contract(history)
        if not contract_res.passed:
            raise ValueError(f"Data contract failed: {contract_res.errors}")
        assert_no_leakage(PRODUCTION_EXOG_COLUMNS)

        if len(history) < cfg.min_history_hours:
            raise ValueError(
                f"Insufficient history for retraining: got {len(history)}h, need >= {cfg.min_history_hours}h."
            )

        indexed = history.copy()
        indexed["timestamp"] = pd.to_datetime(indexed["timestamp"], utc=True)
        indexed = indexed.set_index("timestamp").sort_index()
        indexed.index.freq = "h"
        y = indexed["cpu_avg"]
        exog = indexed[PRODUCTION_EXOG_COLUMNS]

        champ_eval = _evaluate_existing_champion(champion_entry, champion_artifact, y, exog, cfg)

        warm_start_params = (
            np.asarray(champion_artifact["params"], dtype=float)
            if (
                champion_entry.model_type == "sarimax"
                and isinstance(champion_artifact, dict)
                and tuple(champion_artifact.get("order", ())) == DEFAULT_SARIMAX_ORDER
                and tuple(champion_artifact.get("seasonal_order", ())) == DEFAULT_SARIMAX_SEASONAL_ORDER
                and champion_artifact.get("params") is not None
            )
            else None
        )
        sar_eval = (
            candidate_sarimax_evaluator(y, exog, cfg)
            if candidate_sarimax_evaluator is not None
            else _evaluate_sarimax_candidate(
                y,
                exog,
                DEFAULT_SARIMAX_ORDER,
                DEFAULT_SARIMAX_SEASONAL_ORDER,
                cfg,
                initial_start_params=warm_start_params,
            )
        )
        xgb_eval = (
            candidate_xgb_evaluator(y, cfg)
            if candidate_xgb_evaluator is not None
            else _evaluate_xgboost_candidate(y, cfg)
        )

        # Log Champion reference run + both candidates to local MLflow
        if champion_entry.model_type == "sarimax":
            log_sarimax_run(
                spec=champion_artifact,
                metrics={
                    "cv_mae": champ_eval.cv_mae,
                    "cv_rmse": champ_eval.cv_rmse,
                    "test_mae": champ_eval.test_mae,
                    "test_rmse": champ_eval.test_rmse,
                    "naive_cv_mae": champ_eval.naive_cv_mae,
                },
                run_name=f"champion-{champion_entry.version_id}",
                experiment_name=experiment_name,
                tracking_dir=ml_dir,
                params={"trigger": trigger_reason},
                tags={"role": "champion", "version_id": champion_entry.version_id},
            )
        else:
            log_xgboost_run(
                model=champion_artifact,
                feature_columns=FEATURE_COLUMNS,
                metrics={
                    "cv_mae": champ_eval.cv_mae,
                    "cv_rmse": champ_eval.cv_rmse,
                    "test_mae": champ_eval.test_mae,
                    "test_rmse": champ_eval.test_rmse,
                    "naive_cv_mae": champ_eval.naive_cv_mae,
                },
                horizon=cfg.horizon,
                run_name=f"champion-{champion_entry.version_id}",
                experiment_name=experiment_name,
                tracking_dir=ml_dir,
                params={"trigger": trigger_reason},
                tags={"role": "champion", "version_id": champion_entry.version_id},
            )

        candidates = [sar_eval, xgb_eval]
        passing: list[CandidateEvaluation] = []

        for cand in candidates:
            metrics_dict = {
                "cv_mae": cand.cv_mae,
                "cv_rmse": cand.cv_rmse,
                "test_mae": cand.test_mae,
                "test_rmse": cand.test_rmse,
                "naive_cv_mae": cand.naive_cv_mae,
                "naive_test_mae": cand.naive_test_mae,
            }
            if cand.model_type == "sarimax":
                tracked = log_sarimax_run(
                    spec=cand.artifact,
                    metrics=metrics_dict,
                    run_name=f"candidate-sarimax",
                    experiment_name=experiment_name,
                    tracking_dir=ml_dir,
                    params={"trigger": trigger_reason},
                    tags={"role": "candidate", "trigger": trigger_reason},
                )
            else:
                tracked = log_xgboost_run(
                    model=cand.artifact,
                    feature_columns=FEATURE_COLUMNS,
                    metrics=metrics_dict,
                    horizon=cfg.horizon,
                    run_name=f"candidate-xgboost",
                    experiment_name=experiment_name,
                    tracking_dir=ml_dir,
                    params={"trigger": trigger_reason},
                    tags={"role": "candidate", "trigger": trigger_reason},
                )
            cand.mlflow_run_id = tracked.run_id

            passed, reasons, promo = check_promotion_gates(
                cand,
                champion_cv_mae=champ_eval.cv_mae,
                champion_test_mae=champ_eval.test_mae,
                gate_cfg=cfg,
            )
            cand.passed_gates = passed
            cand.rejection_reasons = reasons
            cand.promotion_result = promo

            reg_entry = register_model_version(
                model_type=cand.model_type,
                artifact_source=cand.artifact,
                metrics=metrics_dict,
                mlflow_run_id=tracked.run_id,
                status="candidate",
                metadata={
                    **cand.metadata,
                    "trigger_reason": trigger_reason,
                    "champion_cv_mae_at_eval": champ_eval.cv_mae,
                    "champion_test_mae_at_eval": champ_eval.test_mae,
                    "improvement_pct": round(promo.improvement_pct, 2),
                },
                registry_dir=reg_dir,
            )
            cand.registered_version = reg_entry

            if passed:
                passing.append(cand)
            else:
                reason_text = "; ".join(reasons)
                record_version_decision(
                    reg_entry.version_id,
                    status="rejected",
                    reason=reason_text,
                    metadata_updates={"rejection_reasons": reasons},
                    registry_dir=reg_dir,
                )

        if passing:
            winner = min(passing, key=lambda c: c.cv_mae)
            for other in passing:
                if other is not winner and other.registered_version is not None:
                    loss_reason = (
                        f"Outperformed by {winner.model_type} "
                        f"({winner.cv_mae:.3f} < {other.cv_mae:.3f})."
                    )
                    other.passed_gates = False
                    other.rejection_reasons.append(loss_reason)
                    record_version_decision(
                        other.registered_version.version_id,
                        status="rejected",
                        reason=loss_reason,
                        metadata_updates={"rejection_reasons": list(other.rejection_reasons)},
                        registry_dir=reg_dir,
                    )

            assert winner.registered_version is not None
            assert winner.promotion_result is not None
            set_active_champion(
                version_id=winner.registered_version.version_id,
                reason=(
                    f"Promoted {winner.model_type} ({trigger_reason}): "
                    f"CV MAE {champ_eval.cv_mae:.3f} -> {winner.cv_mae:.3f} "
                    f"({winner.promotion_result.improvement_pct:+.2f}%), "
                    f"Test MAE {champ_eval.test_mae:.3f} -> {winner.test_mae:.3f}."
                ),
                registry_dir=reg_dir,
                previous_status="archived",
                action="promote",
            )
            return LifecycleReport(
                champion_before=champion_entry.version_id,
                champion_after=winner.registered_version.version_id,
                promoted_version=winner.registered_version.version_id,
                status="promoted",
                evaluations=candidates,
            )

        return LifecycleReport(
            champion_before=champion_entry.version_id,
            champion_after=champion_entry.version_id,
            promoted_version=None,
            status="kept_champion",
            evaluations=candidates,
        )

    except Exception as exc:
        log.error("Retraining lifecycle failed (%s); preserving active champion %s.", exc, champion_entry.version_id)
        record_lifecycle_event(
            action="retrain_failed",
            reason=str(exc),
            version_id=champion_entry.version_id,
            registry_dir=reg_dir,
        )
        return LifecycleReport(
            champion_before=champion_entry.version_id,
            champion_after=champion_entry.version_id,
            promoted_version=None,
            status="failed",
            evaluations=[],
            error=str(exc),
        )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    p = argparse.ArgumentParser(description="MLOps Model Lifecycle CLI")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="Show active champion, versions, and audit history.")

    p_retrain = sub.add_parser("retrain", help="Run Champion/Challenger retraining & promotion evaluation.")
    p_retrain.add_argument(
        "--csv",
        type=Path,
        default=REPO_ROOT / "data" / "processed" / "cloud_metrics_hourly.csv",
    )
    p_retrain.add_argument("--reason", default="manual_cli_retrain")
    p_retrain.add_argument("--n-folds", type=int, default=5)
    p_retrain.add_argument("--sarimax-maxiter", type=int, default=200)

    p_rb = sub.add_parser("rollback", help="Roll back active champion to a previous version.")
    p_rb.add_argument("--version", default=None, help="Target version ID (defaults to previous champion).")
    p_rb.add_argument("--reason", default="Manual operator rollback")

    args = p.parse_args(argv)
    init_registry()

    if args.command == "status":
        champ = get_active_champion()
        manifest = load_manifest()
        print(f"Active Champion: {champ.version_id} ({champ.model_type}, status={champ.status})")
        print(f"Versions ({len(manifest['versions'])}):")
        for v in list_versions():
            print(f"  - {v.version_id}: {v.model_type:8s} | {v.status:11s} | metrics={v.metrics}")
        return 0

    if args.command == "retrain":
        df = pd.read_csv(args.csv, parse_dates=["timestamp"])
        gate_cfg = PromotionGateConfig(
            n_folds=args.n_folds,
            sarimax_maxiter=args.sarimax_maxiter,
        )
        report = retrain_and_evaluate(df, gate_cfg=gate_cfg, trigger_reason=args.reason)
        print(f"Retrain status: {report.status} | Champion: {report.champion_before} -> {report.champion_after}")
        for ev in report.evaluations:
            print(
                f"  - {ev.model_type}: cv_mae={ev.cv_mae} test_mae={ev.test_mae} "
                f"passed={ev.passed_gates} reasons={ev.rejection_reasons}"
            )
        return 0 if report.status != "failed" else 1

    if args.command == "rollback":
        restored = rollback_champion(target_version=args.version, reason=args.reason)
        print(f"Rolled back active champion to {restored.version_id} ({restored.model_type})")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
