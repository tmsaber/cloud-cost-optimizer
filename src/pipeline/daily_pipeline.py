"""
daily_pipeline.py

Automated daily forecasting, prediction-tracking, and provisioning pipeline
for the Dynamic Energy & Cloud Cost Optimizer.

Steps executed:
  1. Load / update hourly metrics via src/ingest_aws_data.py (unless --skip-ingest).
  2. Validate schema and leakage rules via src/data/contract.py.
  3. Backfill actuals & error metrics into prior data/predictions/forecast_*.csv
     files (Level 4 tracking) and check rolling MAE for drift.
  4. Load the production SARIMAX model spec (or refit on --refit / drift / missing).
  5. Forecast the next 24 hours of CPU utilization.
  6. Save predictions to data/predictions/forecast_YYYY-MM-DD.csv.
  7. Generate and save the 24h On-Demand vs Spot provisioning schedule to
     data/predictions/schedule_YYYY-MM-DD.csv via src/cost_optimizer.py.

Run with:
    python -m src.pipeline.daily_pipeline
    python -m src.pipeline.daily_pipeline --no-mock          # live AWS ingestion
    python -m src.pipeline.daily_pipeline --skip-ingest      # reuse existing CSV
    python -m src.pipeline.daily_pipeline --refit            # force SARIMAX refit
"""

from __future__ import annotations

import argparse
import logging
import os
import pickle
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.cost_optimizer import (  # noqa: E402
    DEFAULT_MODEL_PATH as MODEL_PATH,
    OptimizerConfig,
    build_schedule_from_forecast,
    estimate_burst_headroom_pct,
    forecast_with_champion,
    load_spot_targets,
    price_schedule,
    select_best_spot_target,
    summarize_savings,
)
from src.data.contract import assert_no_leakage, check_freshness, validate_contract  # noqa: E402
from src.data.provenance import DataProvenance, SourceKind  # noqa: E402
from src.mlops.drift import DriftConfig, evaluate_drift  # noqa: E402
from src.mlops.lifecycle import PromotionGateConfig, retrain_and_evaluate  # noqa: E402
from src.mlops.registry import DEFAULT_REGISTRY_DIR, init_registry, load_champion_model  # noqa: E402
from src.mlops.tracking import DEFAULT_MLRUNS_DIR  # noqa: E402
from src.models.spot_forecaster import forecast_spot_prices  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("daily_pipeline")

CSV_PATH = REPO_ROOT / "data" / "processed" / "cloud_metrics_hourly.csv"
PREDICTIONS_DIR = REPO_ROOT / "data" / "predictions"
REGISTRY_DIR = DEFAULT_REGISTRY_DIR
MLRUNS_DIR = DEFAULT_MLRUNS_DIR

FORECAST_HORIZON = 24
DEFAULT_ORDER = (1, 1, 1)
DEFAULT_SEASONAL_ORDER = (1, 1, 1, 24)
FIT_MAXITER = 200
PRODUCTION_EXOG_COLUMNS = ["is_weekend"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    load_dotenv(REPO_ROOT / ".env")

    p = argparse.ArgumentParser(description="Daily forecasting & cost optimization pipeline.")
    p.add_argument(
        "--mock",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use mock ingestion (--no-mock to pull live AWS metrics).",
    )
    p.add_argument(
        "--skip-ingest",
        action="store_true",
        help="Skip ingestion and use the existing processed hourly CSV.",
    )
    p.add_argument("--asg-name", default=os.getenv("ASG_NAME", "my-production-asg"))
    p.add_argument("--instance-types", default=os.getenv("INSTANCE_TYPES", "c5.xlarge,m5.xlarge"))
    p.add_argument("--availability-zones", default=os.getenv("AVAILABILITY_ZONES", "us-east-1a,us-east-1b"))
    p.add_argument("--region", default=os.getenv("AWS_DEFAULT_REGION", "us-east-1"))
    p.add_argument("--lookback-days", type=int, default=int(os.getenv("LOOKBACK_DAYS", 30)))
    p.add_argument("--period-seconds", type=int, default=int(os.getenv("PERIOD_SECONDS", 3600)))
    p.add_argument(
        "--refit",
        action="store_true",
        help="Run Champion/Challenger retraining & promotion evaluation before forecasting.",
    )
    p.add_argument(
        "--retrain",
        action="store_true",
        help="Alias for --refit: run Champion/Challenger retraining & evaluation.",
    )
    p.add_argument(
        "--drift-mae-threshold",
        type=float,
        default=8.0,
        help="Trigger automatic model refit if rolling backfilled MAE exceeds this value.",
    )
    p.add_argument(
        "--drift-psi-threshold",
        type=float,
        default=0.25,
        help="Trigger automatic Champion/Challenger evaluation if CPU PSI >= this threshold.",
    )
    p.add_argument(
        "--drift-ks-threshold",
        type=float,
        default=0.20,
        help="Minimum KS D-statistic (with p<=0.01) to trigger statistical CPU drift retraining.",
    )
    p.add_argument("--n-folds", type=int, default=5, help="Walk-forward CV folds for retraining.")
    p.add_argument("--sarimax-maxiter", type=int, default=200, help="Max optimizer iterations per SARIMAX fit.")
    p.add_argument(
        "--on-demand-price",
        type=float,
        default=None,
        help="Optional manual On-Demand $/hr override (auto-resolved from pricing catalog if omitted).",
    )
    p.add_argument("--fleet-size", type=int, default=4)
    p.add_argument("--target-utilization", type=float, default=70.0)
    p.add_argument("--baseline-mode", choices=("lower", "point"), default="lower")
    p.add_argument("--min-instances", type=int, default=1)
    p.add_argument("--max-instances", type=int, default=None)
    p.add_argument("--max-spot-fraction", type=float, default=0.65)
    p.add_argument("--hysteresis-cpu-pct", type=float, default=3.0)
    p.add_argument(
        "--max-data-age-hours",
        type=float,
        default=6.0,
        help="Fail if latest observation is older than this many hours (unless --allow-stale).",
    )
    p.add_argument(
        "--allow-stale",
        action="store_true",
        help="Warn instead of exiting when input data exceeds --max-data-age-hours.",
    )
    return p.parse_args(argv)


# --------------------------------------------------------------------------- #
# Step 1-2: Load / update historical data
# --------------------------------------------------------------------------- #
def load_or_update_data(args: argparse.Namespace, csv_path: Path | None = None) -> pd.DataFrame:
    """Runs ingestion via src/ingest_aws_data.py unless --skip-ingest is set."""
    target_csv = csv_path or CSV_PATH
    if args.skip_ingest:
        log.info("--skip-ingest set; reading existing CSV at %s", target_csv)
        if not target_csv.exists():
            raise FileNotFoundError(
                f"No CSV at {target_csv}. Run without --skip-ingest or run ingest_aws_data.py first."
            )
        return pd.read_csv(target_csv, parse_dates=["timestamp"])

    from src import ingest_aws_data

    instance_types = [t.strip() for t in args.instance_types.split(",") if t.strip()]
    azs = [a.strip() for a in args.availability_zones.split(",") if a.strip()]
    log.info("Running ingestion (mock=%s) via src/ingest_aws_data.py ...", args.mock)
    ingest_aws_data.run_ingestion(
        asg_name=args.asg_name,
        instance_types=instance_types,
        availability_zones=azs,
        region=args.region,
        lookback_days=args.lookback_days,
        period_seconds=args.period_seconds,
        mock=args.mock,
        output_path=target_csv,
    )
    return pd.read_csv(target_csv, parse_dates=["timestamp"])


# --------------------------------------------------------------------------- #
# Step 3: Validate
# --------------------------------------------------------------------------- #
def validate(df: pd.DataFrame) -> None:
    result = validate_contract(df)
    log.info(result.report())
    if not result.passed:
        raise ValueError("Data contract validation FAILED -- refusing to forecast on invalid data.")
    assert_no_leakage(PRODUCTION_EXOG_COLUMNS)


# --------------------------------------------------------------------------- #
# Step 3b: Backfill actuals & monitor rolling forecast accuracy (Level 4)
# --------------------------------------------------------------------------- #
def backfill_predictions(
    history: pd.DataFrame,
    predictions_dir: Path | None = None,
) -> dict:
    """
    Backfills actual `cpu_avg` values and error columns in prior
    `forecast_*.csv` files whenever observed timestamps exist in `history`.
    Returns rolling accuracy statistics across all evaluated rows.
    """
    pred_dir = predictions_dir or PREDICTIONS_DIR
    if not pred_dir.exists():
        return {
            "files_checked": 0,
            "rows_backfilled": 0,
            "evaluated_rows": 0,
            "rolling_mae": None,
            "rolling_mape": None,
        }

    actual_lookup = (
        history[["timestamp", "cpu_avg"]]
        .dropna()
        .assign(timestamp=lambda d: pd.to_datetime(d["timestamp"], utc=True))
        .drop_duplicates(subset=["timestamp"])
        .set_index("timestamp")["cpu_avg"]
    )

    files_checked = 0
    rows_backfilled = 0
    all_abs_errors: list[float] = []
    all_pct_errors: list[float] = []

    for pred_file in sorted(pred_dir.glob("forecast_*.csv")):
        files_checked += 1
        pred_df = pd.read_csv(pred_file)
        if "target_timestamp" not in pred_df.columns or "predicted_value" not in pred_df.columns:
            continue

        ts = pd.to_datetime(pred_df["target_timestamp"], utc=True)
        matched_actuals = ts.map(actual_lookup)

        for col in ("actual_value", "error", "absolute_error", "percentage_error"):
            if col not in pred_df.columns:
                pred_df[col] = np.nan

        needs_fill = pred_df["actual_value"].isna() & matched_actuals.notna()
        if needs_fill.any():
            actual_vals = matched_actuals[needs_fill].astype(float)
            pred_vals = pred_df.loc[needs_fill, "predicted_value"].astype(float)
            err = actual_vals - pred_vals
            abs_err = err.abs()
            pct_err = np.where(actual_vals != 0, (abs_err / actual_vals.abs()) * 100.0, np.nan)

            pred_df.loc[needs_fill, "actual_value"] = actual_vals
            pred_df.loc[needs_fill, "error"] = err
            pred_df.loc[needs_fill, "absolute_error"] = abs_err
            pred_df.loc[needs_fill, "percentage_error"] = pct_err

            rows_backfilled += int(needs_fill.sum())
            pred_df.to_csv(pred_file, index=False)

        evaluated = pred_df["absolute_error"].dropna()
        if not evaluated.empty:
            all_abs_errors.extend(evaluated.astype(float).tolist())
        pct_evaluated = pred_df["percentage_error"].dropna()
        if not pct_evaluated.empty:
            all_pct_errors.extend(pct_evaluated.astype(float).tolist())

    rolling_mae = float(np.mean(all_abs_errors)) if all_abs_errors else None
    rolling_mape = float(np.mean(all_pct_errors)) if all_pct_errors else None

    return {
        "files_checked": files_checked,
        "rows_backfilled": rows_backfilled,
        "evaluated_rows": len(all_abs_errors),
        "rolling_mae": round(rolling_mae, 3) if rolling_mae is not None else None,
        "rolling_mape": round(rolling_mape, 3) if rolling_mape is not None else None,
    }


# --------------------------------------------------------------------------- #
# Step 4: Fit or reload the production model
# --------------------------------------------------------------------------- #
def get_production_model(
    history: pd.DataFrame,
    refit: bool = False,
    model_path: Path | None = None,
):
    import statsmodels.api as sm

    target_model_path = model_path or MODEL_PATH
    indexed = history.set_index("timestamp").sort_index()
    indexed.index.freq = "h"
    y = indexed["cpu_avg"]
    exog = indexed[PRODUCTION_EXOG_COLUMNS]

    if target_model_path.exists() and not refit:
        log.info("Loading production model spec from %s", target_model_path)
        with open(target_model_path, "rb") as f:
            spec = pickle.load(f)

        spec_exog = list(spec.get("exog_columns", []))
        if spec_exog != PRODUCTION_EXOG_COLUMNS:
            log.warning(
                "Saved model exog_columns=%s differs from production=%s; refitting.",
                spec_exog,
                PRODUCTION_EXOG_COLUMNS,
            )
        else:
            assert_no_leakage(spec_exog)
            mod = sm.tsa.statespace.SARIMAX(
                y,
                exog=exog,
                order=spec["order"],
                seasonal_order=spec["seasonal_order"],
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            res = mod.smooth(spec["params"])
            log.info(
                "Reconstructed model order=%s seasonal_order=%s (instant, no re-fit)",
                spec["order"],
                spec["seasonal_order"],
            )
            return res, spec

    log.info("Fitting SARIMAX order=%s seasonal_order=%s", DEFAULT_ORDER, DEFAULT_SEASONAL_ORDER)
    mod = sm.tsa.statespace.SARIMAX(
        y,
        exog=exog,
        order=DEFAULT_ORDER,
        seasonal_order=DEFAULT_SEASONAL_ORDER,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    res = mod.fit(disp=False, maxiter=FIT_MAXITER)
    converged = bool(res.mle_retvals.get("converged", False))
    log.info("Fit complete. AIC=%.2f  Converged=%s", res.aic, converged)
    if not converged:
        log.warning("Model did not converge within %d iterations.", FIT_MAXITER)

    spec = {
        "order": DEFAULT_ORDER,
        "seasonal_order": DEFAULT_SEASONAL_ORDER,
        "params": res.params.values,
        "exog_columns": PRODUCTION_EXOG_COLUMNS,
        "converged": converged,
    }
    target_model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(target_model_path, "wb") as f:
        pickle.dump(spec, f)
    log.info("Saved new production model spec to %s", target_model_path)

    return res, spec


# --------------------------------------------------------------------------- #
# Step 5: Forecast
# --------------------------------------------------------------------------- #
def forecast(res, history: pd.DataFrame, horizon: int = FORECAST_HORIZON) -> pd.DataFrame:
    last_ts = pd.to_datetime(history["timestamp"], utc=True).max()
    future_index = pd.date_range(last_ts + pd.Timedelta(hours=1), periods=horizon, freq="h")
    future_exog = pd.DataFrame(
        {"is_weekend": (future_index.dayofweek >= 5).astype(int)}, index=future_index
    )

    fc = res.get_forecast(steps=horizon, exog=future_exog)
    point = fc.predicted_mean.clip(lower=0, upper=100)
    ci = fc.conf_int(alpha=0.05)
    ci.columns = ["lower_bound", "upper_bound"]
    ci = ci.clip(lower=0, upper=100)

    return pd.DataFrame(
        {
            "target_timestamp": point.index,
            "predicted_value": point.values,
            "lower_bound": ci["lower_bound"].values,
            "upper_bound": ci["upper_bound"].values,
        }
    )


# --------------------------------------------------------------------------- #
# Step 6: Save predictions & provisioning schedule
# --------------------------------------------------------------------------- #
def save_predictions(
    predictions: pd.DataFrame,
    order: tuple[int, int, int] | None = None,
    seasonal_order: tuple[int, int, int, int] | None = None,
    predictions_dir: Path | None = None,
    run_date: str | None = None,
    data_end_timestamp: pd.Timestamp | None = None,
    model_name: str = "sarimax",
    model_version: str | None = None,
    champion_version: str | None = None,
) -> Path:
    pred_dir = predictions_dir or PREDICTIONS_DIR
    predictions = predictions.copy()
    now_utc = datetime.now(timezone.utc)
    predictions.insert(0, "forecast_id", [str(uuid.uuid4()) for _ in range(len(predictions))])
    predictions.insert(1, "forecast_created_at", now_utc)
    predictions["data_end_timestamp"] = data_end_timestamp
    predictions["model_name"] = model_name
    if model_version is not None:
        predictions["model_version"] = model_version
    elif order is not None and seasonal_order is not None:
        predictions["model_version"] = f"{order}x{seasonal_order}"
    else:
        predictions["model_version"] = champion_version or "unknown"
    predictions["champion_version"] = champion_version or "legacy"
    predictions["actual_value"] = pd.NA
    predictions["error"] = pd.NA
    predictions["absolute_error"] = pd.NA
    predictions["percentage_error"] = pd.NA

    pred_dir.mkdir(parents=True, exist_ok=True)
    date_tag = run_date or now_utc.strftime("%Y-%m-%d")
    out_path = pred_dir / f"forecast_{date_tag}.csv"
    predictions.to_csv(out_path, index=False)
    log.info("Saved %d predictions to %s", len(predictions), out_path)
    return out_path


def save_schedule(
    history: pd.DataFrame,
    predictions: pd.DataFrame,
    config: OptimizerConfig,
    predictions_dir: Path | None = None,
    run_date: str | None = None,
    spot_csv_path: Path | None = None,
    provenance_path: Path | None = None,
    eligible_instance_types: list[str] | None = None,
    champion_version: str | None = None,
) -> tuple[Path, pd.DataFrame, dict]:
    pred_dir = predictions_dir or PREDICTIONS_DIR
    idx = pd.DatetimeIndex(pd.to_datetime(predictions["target_timestamp"], utc=True))
    point_forecast = pd.Series(predictions["predicted_value"].values, index=idx)
    conf_int = pd.DataFrame(
        {
            "cpu_lower": predictions["lower_bound"].values,
            "cpu_upper": predictions["upper_bound"].values,
        },
        index=idx,
    )
    data_end_ts = pd.to_datetime(history["timestamp"], utc=True).max()

    prov_file = provenance_path or (CSV_PATH.parent / "ingestion_metadata.json")
    if prov_file.exists():
        prov = DataProvenance.load(prov_file)
        config.cpu_source = prov.cpu_source
        config.spot_source = prov.spot_source

    if config.burst_headroom_enabled and config.burst_headroom_pct == 0.0:
        config.burst_headroom_pct = estimate_burst_headroom_pct(history)

    spot_file = spot_csv_path or (CSV_PATH.parent / "spot_prices_hourly.csv")
    selected_itype = None
    selected_az = None
    spot_p95 = None
    spot_risk_adj = None
    spot_fc = None
    if spot_file.exists():
        spot_targets = load_spot_targets(spot_file)
        if not spot_targets.empty:
            manual_od = (
                config.on_demand_price_per_hour
                if config.on_demand_source == SourceKind.MANUAL_OVERRIDE
                else None
            )
            best, _ = select_best_spot_target(
                spot_targets,
                region=config.region,
                instance_types=eligible_instance_types or ([config.instance_type] if config.instance_type else None),
                risk_weight=config.spot_risk_weight,
                use_live_aws_pricing=config.use_live_aws_pricing,
                manual_on_demand_override=manual_od,
            )
            last_spot_price = best.spot_median
            spot_p95 = best.spot_p95
            spot_risk_adj = best.risk_adjusted_spot_price
            selected_itype = best.instance_type
            selected_az = best.availability_zone
            config.on_demand_price_per_hour = best.on_demand_price
            config.on_demand_source = best.on_demand_source
            config.spot_source = best.spot_source
            target_hist = spot_targets[
                (spot_targets["instance_type"] == best.instance_type)
                & (spot_targets["availability_zone"] == best.availability_zone)
            ]
            spot_fc = forecast_spot_prices(target_hist, horizon=len(point_forecast))
        else:
            last_spot_price = float(history.sort_values("timestamp")["spot_price_avg"].iloc[-1])
            spot_fc = forecast_spot_prices(history, horizon=len(point_forecast))
    else:
        sorted_hist = history.sort_values("timestamp").iloc[-min(len(history), 168) :]
        last_spot_price = float(sorted_hist["spot_price_avg"].median())
        if "spot_price_max" in sorted_hist.columns:
            spot_p95 = float(sorted_hist["spot_price_max"].quantile(0.95))
        spot_fc = forecast_spot_prices(history, horizon=len(point_forecast))

    log.info(
        "Spot price forecast method=%s (cv_model=%s, cv_baseline=%s)",
        spot_fc.method if spot_fc else "trailing_quantile",
        spot_fc.cv_mae_model if spot_fc else None,
        spot_fc.cv_mae_baseline if spot_fc else None,
    )
    schedule = build_schedule_from_forecast(
        point_forecast,
        conf_int,
        last_spot_price,
        config,
        spot_p95_price=spot_p95,
        spot_risk_adjusted_price=spot_risk_adj,
        selected_instance_type=selected_itype,
        selected_az=selected_az,
        spot_price_forecast=spot_fc.p50 if spot_fc and spot_fc.method == "xgboost_quantile" else None,
        spot_p95_forecast=spot_fc.p95 if spot_fc and spot_fc.method == "xgboost_quantile" else None,
        spot_forecast_method=spot_fc.method if spot_fc else "trailing_quantile",
    )
    priced = price_schedule(schedule, config)
    priced["data_end_timestamp"] = data_end_ts
    if champion_version is not None:
        priced["champion_version"] = champion_version
    summary = summarize_savings(priced)

    pred_dir.mkdir(parents=True, exist_ok=True)
    date_tag = run_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    schedule_path = pred_dir / f"schedule_{date_tag}.csv"
    priced.to_csv(schedule_path)
    log.info("Saved 24h provisioning schedule to %s (savings: $%.2f / %.1f%%)",
             schedule_path, summary["total_savings"], summary["savings_pct"])
    return schedule_path, priced, summary


# --------------------------------------------------------------------------- #
# Step 7: Main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    log.info("=== Daily pipeline starting ===")
    history = load_or_update_data(args)
    validate(history)

    freshness = check_freshness(history, max_age_hours=args.max_data_age_hours)
    if not freshness.is_fresh:
        if args.allow_stale:
            log.warning(
                "STALE DATA OVERRIDE (--allow-stale): %s Proceeding anyway.",
                freshness.message,
            )
        else:
            log.error(
                "%s Aborting without writing forecast or schedule (pass --allow-stale to override).",
                freshness.message,
            )
            return 1
    else:
        log.info(freshness.message)

    tracking = backfill_predictions(history, PREDICTIONS_DIR)
    log.info("Prediction tracking summary: %s", tracking)

    drift_cfg = DriftConfig(
        mae_drift_threshold=args.drift_mae_threshold,
        psi_drift_threshold=args.drift_psi_threshold,
        ks_stat_threshold=args.drift_ks_threshold,
    )
    drift_report = evaluate_drift(history, PREDICTIONS_DIR, config=drift_cfg)
    log.info(drift_report.summary_text())
    for warn_msg in drift_report.warnings:
        log.warning("Drift notice: %s", warn_msg)

    mae_triggered = (
        tracking["rolling_mae"] is not None
        and tracking["rolling_mae"] > args.drift_mae_threshold
    )
    drift_triggered = mae_triggered or drift_report.drift_detected
    reg_dir = REGISTRY_DIR
    ml_dir = MLRUNS_DIR
    init_registry(registry_dir=reg_dir, seed_model_path=MODEL_PATH)

    if drift_triggered or args.refit or args.retrain:
        if mae_triggered and drift_report.trigger_reasons:
            trigger_reason = (
                f"mae_drift({tracking['rolling_mae']}>{args.drift_mae_threshold}); "
                + "; ".join(drift_report.trigger_reasons)
            )
        elif mae_triggered:
            trigger_reason = f"mae_drift({tracking['rolling_mae']}>{args.drift_mae_threshold})"
        elif drift_report.drift_detected:
            trigger_reason = "statistical_drift(" + "; ".join(drift_report.trigger_reasons) + ")"
        else:
            trigger_reason = "manual_cli_retrain"
        log.warning(
            "Triggering Champion/Challenger retraining (%s) — existing champion preserved unless gates pass.",
            trigger_reason,
        )
        retrain_kwargs: dict = {
            "registry_dir": reg_dir,
            "tracking_dir": ml_dir,
            "seed_model_path": MODEL_PATH,
            "trigger_reason": trigger_reason,
        }
        if args.n_folds != 5 or args.sarimax_maxiter != 200:
            retrain_kwargs["gate_cfg"] = PromotionGateConfig(
                n_folds=args.n_folds,
                sarimax_maxiter=args.sarimax_maxiter,
            )
        lifecycle_report = retrain_and_evaluate(history, **retrain_kwargs)
        log.info(
            "Lifecycle result: status=%s | champion %s -> %s",
            lifecycle_report.status,
            lifecycle_report.champion_before,
            lifecycle_report.champion_after,
        )

    champion_entry, champion_artifact = load_champion_model(registry_dir=reg_dir)
    indexed_history = history.set_index("timestamp").sort_index()
    indexed_history.index.freq = "h"
    point_fc, ci_fc = forecast_with_champion(
        indexed_history,
        model_type=champion_entry.model_type,
        artifact=champion_artifact,
        horizon=FORECAST_HORIZON,
        metrics=champion_entry.metrics,
    )
    predictions = pd.DataFrame(
        {
            "target_timestamp": point_fc.index,
            "predicted_value": point_fc.values,
            "lower_bound": ci_fc["cpu_lower"].values,
            "upper_bound": ci_fc["cpu_upper"].values,
        }
    )

    if champion_entry.model_type == "sarimax":
        model_ver_label = f"{tuple(champion_artifact['order'])}x{tuple(champion_artifact['seasonal_order'])}"
    else:
        model_ver_label = f"xgboost-{champion_entry.version_id}"

    forecast_path = save_predictions(
        predictions,
        predictions_dir=PREDICTIONS_DIR,
        data_end_timestamp=freshness.last_timestamp,
        model_name=champion_entry.model_type,
        model_version=model_ver_label,
        champion_version=champion_entry.version_id,
    )

    instance_types = [t.strip() for t in args.instance_types.split(",") if t.strip()]
    opt_config = OptimizerConfig(
        instance_type=instance_types[0] if instance_types else "c5.xlarge",
        region=args.region,
        on_demand_price_per_hour=args.on_demand_price,
        current_fleet_size=args.fleet_size,
        target_utilization_pct=args.target_utilization,
        baseline_mode=args.baseline_mode,
        min_instances=args.min_instances,
        max_instances=args.max_instances,
        max_spot_fraction=args.max_spot_fraction,
        hysteresis_cpu_pct=args.hysteresis_cpu_pct,
    )
    schedule_path, _, summary = save_schedule(
        history,
        predictions,
        opt_config,
        eligible_instance_types=instance_types or None,
        champion_version=champion_entry.version_id,
    )

    log.info("=== Daily pipeline complete ===")
    log.info(
        "Forecast summary:\n%s",
        predictions[["target_timestamp", "predicted_value", "lower_bound", "upper_bound"]].to_string(index=False),
    )
    log.info("Forecast CSV: %s | Schedule CSV: %s | 24h Savings: $%.2f (%.1f%%)",
             forecast_path, schedule_path, summary["total_savings"], summary["savings_pct"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
