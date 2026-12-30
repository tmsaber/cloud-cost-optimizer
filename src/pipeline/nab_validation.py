"""
nab_validation.py

Validates the forecasting, champion/challenger, and cost-optimization
pipeline on real AWS CloudWatch CPU/ASG traces from Numenta's Anomaly
Benchmark (NAB), using strict leakage-free walk-forward evaluation.

Does NOT modify `models/production/sarimax_cpu_model.pkl`.

Run with:
    python -m src.pipeline.nab_validation
    python -m src.pipeline.nab_validation --datasets ec2_5f5533 grok_asg asg_misconfig
"""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error, mean_squared_error

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cost_optimizer import (  # noqa: E402
    OptimizerConfig,
    build_schedule_from_forecast,
    price_schedule,
    summarize_savings,
)
from src.data.contract import assert_no_leakage  # noqa: E402
from src.data.nab_loader import (  # noqa: E402
    DEFAULT_NAB_SUITE,
    NAB_DATASETS,
    fetch_nab_csv,
    nab_to_hourly_contract_df,
)
from src.features.build_features import MAX_LOOKBACK  # noqa: E402
from src.models.champion_challenger import evaluate_promotion  # noqa: E402
from src.models.xgboost_model import forecast_xgboost, train_xgboost  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("nab_validation")

SARIMAX_ORDER = (1, 1, 1)
SARIMAX_SEASONAL_ORDER = (1, 1, 1, 24)
EXOG_COLUMNS = ["is_weekend"]
FORECAST_HORIZON = 24
FIT_MAXITER = 200


@dataclass
class NabBenchmarkResult:
    dataset_key: str
    hours_total: int
    n_folds: int
    naive_cv_mae: float
    sarimax_cv_mae: float
    sarimax_cv_rmse: float
    sarimax_cv_ci_coverage_pct: float
    xgb_cv_mae: float
    xgb_cv_rmse: float
    cv_promotion_verdict: str
    cv_improvement_pct: float
    naive_test_mae: float
    sarimax_test_mae: float
    xgb_test_mae: float
    test_ci_coverage_pct: float
    savings_lower_usd: float
    savings_lower_pct: float
    savings_point_usd: float
    savings_point_pct: float
    anomaly_hours_in_eval: int
    anomaly_sarimax_mae: float | None
    normal_sarimax_mae: float | None

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _fit_and_forecast_sarimax(
    train_y: pd.Series,
    train_exog: pd.DataFrame,
    future_exog: pd.DataFrame,
    horizon: int = FORECAST_HORIZON,
    maxiter: int = FIT_MAXITER,
) -> tuple[pd.Series, pd.DataFrame]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = sm.tsa.statespace.SARIMAX(
            train_y,
            exog=train_exog,
            order=SARIMAX_ORDER,
            seasonal_order=SARIMAX_SEASONAL_ORDER,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        res = mod.fit(disp=False, maxiter=maxiter)
        fc = res.get_forecast(steps=horizon, exog=future_exog)

    point = fc.predicted_mean.clip(lower=0, upper=100)
    ci = fc.conf_int(alpha=0.05).clip(lower=0, upper=100)
    ci.columns = ["cpu_lower", "cpu_upper"]
    return point, ci


def _seasonal_naive_24h(train_y: pd.Series, val_index: pd.DatetimeIndex) -> pd.Series:
    """Baseline: yesterday's same hour (`y[t - 24h]`)."""
    day_pattern = train_y.iloc[-24:].values
    vals = np.resize(day_pattern, len(val_index))
    return pd.Series(vals, index=val_index)


def evaluate_nab_trace(
    hourly_df: pd.DataFrame,
    dataset_key: str,
    anomaly_timestamps: tuple[str, ...] = (),
    n_folds: int = 5,
    horizon: int = FORECAST_HORIZON,
    max_hours: int | None = 720,
    sarimax_maxiter: int = FIT_MAXITER,
    xgb_params: dict | None = None,
) -> NabBenchmarkResult:
    """
    Runs leakage-free expanding walk-forward CV + untouched 24h test
    evaluation on a contract-valid hourly DataFrame.
    """
    assert_no_leakage(EXOG_COLUMNS)

    df = hourly_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.set_index("timestamp").sort_index()
    if max_hours is not None and len(df) > max_hours:
        df = df.iloc[-max_hours:]
    df.index.freq = "h"

    y = df["cpu_avg"]
    exog = df[EXOG_COLUMNS]

    test_start = len(df) - horizon
    cv_y = y.iloc[:test_start]
    cv_exog = exog.iloc[:test_start]
    test_y = y.iloc[test_start:]
    test_exog = exog.iloc[test_start:]

    # Ensure every fold has >= MAX_LOOKBACK + horizon hours so XGBoost can train
    max_possible_folds = max(1, (len(cv_y) - (MAX_LOOKBACK + horizon)) // horizon)
    actual_folds = min(n_folds, max_possible_folds)
    if actual_folds < 1:
        raise ValueError(
            f"Series too short ({len(df)}h): need >= {MAX_LOOKBACK + 3 * horizon}h for CV + test."
        )

    fold_ends = [len(cv_y) - horizon * (actual_folds - 1 - i) for i in range(actual_folds)]

    naive_maes, sarimax_maes, sarimax_rmses, sarimax_covs = [], [], [], []
    xgb_maes, xgb_rmses = [], []
    eval_rows: list[pd.DataFrame] = []

    for val_end in fold_ends:
        val_start = val_end - horizon
        tr_y = cv_y.iloc[:val_start]
        va_y = cv_y.iloc[val_start:val_end]
        tr_exog = cv_exog.iloc[:val_start]
        va_exog = cv_exog.iloc[val_start:val_end]

        naive_pred = _seasonal_naive_24h(tr_y, va_y.index)
        naive_maes.append(mean_absolute_error(va_y, naive_pred))

        sar_pred, sar_ci = _fit_and_forecast_sarimax(
            tr_y, tr_exog, va_exog, horizon=horizon, maxiter=sarimax_maxiter
        )
        sarimax_maes.append(mean_absolute_error(va_y, sar_pred))
        sarimax_rmses.append(float(np.sqrt(mean_squared_error(va_y, sar_pred))))
        in_ci = ((va_y >= sar_ci["cpu_lower"]) & (va_y <= sar_ci["cpu_upper"])).mean() * 100.0
        sarimax_covs.append(float(in_ci))

        xgb_model = train_xgboost(tr_y, horizon=horizon, params=xgb_params)
        xgb_pred = forecast_xgboost(xgb_model, tr_y, horizon=horizon)
        xgb_maes.append(mean_absolute_error(va_y, xgb_pred))
        xgb_rmses.append(float(np.sqrt(mean_squared_error(va_y, xgb_pred))))

        eval_rows.append(
            pd.DataFrame(
                {"actual": va_y.values, "abs_err": np.abs(va_y.values - sar_pred.values)},
                index=va_y.index,
            )
        )

    # Final untouched 24h test
    naive_test = _seasonal_naive_24h(cv_y, test_y.index)
    naive_test_mae = float(mean_absolute_error(test_y, naive_test))

    sar_test_pred, sar_test_ci = _fit_and_forecast_sarimax(
        cv_y, cv_exog, test_exog, horizon=horizon, maxiter=sarimax_maxiter
    )
    sar_test_mae = float(mean_absolute_error(test_y, sar_test_pred))
    test_cov = float(((test_y >= sar_test_ci["cpu_lower"]) & (test_y <= sar_test_ci["cpu_upper"])).mean() * 100.0)

    xgb_final = train_xgboost(cv_y, horizon=horizon, params=xgb_params)
    xgb_test_pred = forecast_xgboost(xgb_final, cv_y, horizon=horizon)
    xgb_test_mae = float(mean_absolute_error(test_y, xgb_test_pred))

    eval_rows.append(
        pd.DataFrame(
            {"actual": test_y.values, "abs_err": np.abs(test_y.values - sar_test_pred.values)},
            index=test_y.index,
        )
    )
    all_eval = pd.concat(eval_rows).sort_index()

    # Cost optimizer evaluation on test window (both baseline modes)
    last_spot = float(df["spot_price_avg"].iloc[test_start - 1])
    sched_lower = build_schedule_from_forecast(
        sar_test_pred, sar_test_ci, last_spot, OptimizerConfig(baseline_mode="lower")
    )
    sum_lower = summarize_savings(price_schedule(sched_lower, OptimizerConfig(baseline_mode="lower")))

    sched_point = build_schedule_from_forecast(
        sar_test_pred, sar_test_ci, last_spot, OptimizerConfig(baseline_mode="point")
    )
    sum_point = summarize_savings(price_schedule(sched_point, OptimizerConfig(baseline_mode="point")))

    # Anomaly-window vs normal-window MAE (+/- 12h around labeled NAB anomaly timestamps)
    anomaly_mask = pd.Series(False, index=all_eval.index)
    for ts_str in anomaly_timestamps:
        ts_anom = pd.Timestamp(ts_str, tz="UTC")
        anomaly_mask |= (all_eval.index >= ts_anom - pd.Timedelta(hours=12)) & (
            all_eval.index <= ts_anom + pd.Timedelta(hours=12)
        )

    anom_hours = int(anomaly_mask.sum())
    anom_mae = round(float(all_eval.loc[anomaly_mask, "abs_err"].mean()), 3) if anom_hours > 0 else None
    norm_mae = round(float(all_eval.loc[~anomaly_mask, "abs_err"].mean()), 3) if (~anomaly_mask).any() else None

    sar_cv_mae = float(np.mean(sarimax_maes))
    xgb_cv_mae = float(np.mean(xgb_maes))
    promo = evaluate_promotion(sar_cv_mae, xgb_cv_mae, threshold_pct=3.0)

    return NabBenchmarkResult(
        dataset_key=dataset_key,
        hours_total=len(df),
        n_folds=actual_folds,
        naive_cv_mae=round(float(np.mean(naive_maes)), 3),
        sarimax_cv_mae=round(sar_cv_mae, 3),
        sarimax_cv_rmse=round(float(np.mean(sarimax_rmses)), 3),
        sarimax_cv_ci_coverage_pct=round(float(np.mean(sarimax_covs)), 1),
        xgb_cv_mae=round(xgb_cv_mae, 3),
        xgb_cv_rmse=round(float(np.mean(xgb_rmses)), 3),
        cv_promotion_verdict="PROMOTE XGBoost" if promo.promote else "KEEP SARIMAX",
        cv_improvement_pct=round(promo.improvement_pct, 2),
        naive_test_mae=round(naive_test_mae, 3),
        sarimax_test_mae=round(sar_test_mae, 3),
        xgb_test_mae=round(xgb_test_mae, 3),
        test_ci_coverage_pct=round(test_cov, 1),
        savings_lower_usd=sum_lower["total_savings"],
        savings_lower_pct=sum_lower["savings_pct"],
        savings_point_usd=sum_point["total_savings"],
        savings_point_pct=sum_point["savings_pct"],
        anomaly_hours_in_eval=anom_hours,
        anomaly_sarimax_mae=anom_mae,
        normal_sarimax_mae=norm_mae,
    )


def run_nab_suite(
    dataset_keys: list[str] | tuple[str, ...] = DEFAULT_NAB_SUITE,
    cache_dir: Path | None = None,
) -> pd.DataFrame:
    rows = []
    for key in dataset_keys:
        spec = NAB_DATASETS[key]
        log.info("Loading NAB dataset '%s' (%s)...", key, spec.repo_path)
        raw_df = fetch_nab_csv(key, cache_dir=cache_dir)
        hourly_df = nab_to_hourly_contract_df(raw_df)
        log.info("Evaluating '%s' (%d hourly rows)...", key, len(hourly_df))
        res = evaluate_nab_trace(
            hourly_df,
            dataset_key=key,
            anomaly_timestamps=spec.anomaly_timestamps,
        )
        rows.append(res.to_dict())
    return pd.DataFrame(rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate forecasting & optimizer on NAB AWS traces.")
    p.add_argument(
        "--datasets",
        nargs="+",
        default=list(DEFAULT_NAB_SUITE),
        choices=sorted(NAB_DATASETS.keys()),
        help="NAB dataset keys to evaluate.",
    )
    p.add_argument(
        "--save-report",
        type=Path,
        default=None,
        help="Optional CSV path to save the benchmark summary table.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary_df = run_nab_suite(args.datasets)
    print("\n================ NAB REAL-TRACE VALIDATION SUMMARY ================\n")
    print(summary_df.to_string(index=False))

    if args.save_report:
        args.save_report.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(args.save_report, index=False)
        log.info("Saved NAB benchmark report to %s", args.save_report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
