"""
cost_optimizer.py

Step 4: Cost Optimization Decision Engine.

Turns a 24h SARIMAX CPU forecast into a concrete On-Demand vs Spot
provisioning schedule, and computes the dollar savings versus an
all-On-Demand baseline.

This module is deliberately import-only (no top-level execution, no
plotting) so it can be reused identically from:
  - notebooks/04_cost_optimization.ipynb (Step 4 walkthrough)
  - app/streamlit_app.py (Step 5 dashboard)
without duplicating the decision logic in two places.

--------------------------------------------------------------------------
IMPORTANT DESIGN NOTE — future spot price is NOT known at forecast time
--------------------------------------------------------------------------
The SARIMAX model saved by Step 3 was trained with two exogenous inputs:
`spot_price_avg` and `is_weekend`. `is_weekend` for the next 24 hours is
fully knowable in advance (it's calendar arithmetic). `spot_price_avg` for
the next 24 hours is NOT knowable in advance — that's part of what a real
system would be reasoning about, not a given input to it.

Rather than pretend this is solved, `build_future_exog()` uses a
**persistence assumption**: it carries the most recently observed spot
price forward flat across the forecast horizon. This is a defensible
simplification here specifically because Step 3's model summary showed
`spot_price_avg`'s effect on CPU was weak and only marginally significant
— so the CPU forecast is not very sensitive to getting this input slightly
wrong. If you swap in real AWS data and spot price turns out to matter
more for CPU forecasting, replace this persistence assumption with a
proper short-horizon spot price forecast (e.g. its own small ARIMA, or a
simple trend/seasonal-naive model) instead.

The *actual* spot price used for the dollar cost calculation later in this
module (`price_schedule()`) uses this same persisted-forward series — so
the cost numbers inherit the same "assume price holds flat" caveat. This
is flagged again at that function's docstring.

--------------------------------------------------------------------------
NOTE ON THE MOCK SPOT PRICE GENERATOR (src/ingest_aws_data.py)
--------------------------------------------------------------------------
An earlier version of the mock spot price generator had no mean reversion
in its random walk, which let prices drift unboundedly over a 30-day
series (observed climbing to ~$9.50/hr, vs a realistic ~$0.07/hr for
c5.xlarge) — occasional spike events multiplied the price permanently
instead of temporarily. This was fixed to mean-revert toward each instance
type's base price. If your `spot_price_assumed` column in the schedule
below looks unrealistic (e.g. anywhere near On-Demand price or higher for
a normally-much-cheaper Spot instance), re-generate your CSV with the
current version of `ingest_aws_data.py` before trusting the cost numbers.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.data.contract import assert_no_leakage

log = logging.getLogger(__name__)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "production" / "sarimax_cpu_model.pkl"


# --------------------------------------------------------------------------- #
# Config — placeholder values, documented so they're obviously meant to be
# swapped for your real fleet / pricing before treating cost numbers as real.
# --------------------------------------------------------------------------- #
@dataclass
class OptimizerConfig:
    instance_type: str = "c5.xlarge"
    # On-Demand price is NOT in cloud_metrics_hourly.csv (only Spot price is
    # tracked hourly) — On-Demand pricing is essentially static, so it's a
    # config constant here rather than a time series. VERIFY the current
    # rate for your account/region at https://aws.amazon.com/ec2/pricing/on-demand/
    # before treating any cost number from this module as real.
    on_demand_price_per_hour: float = 0.17
    # Number of instances currently running in the ASG right now (used as
    # the reference point for scaling required capacity up/down with the
    # forecast — mirrors how AWS target-tracking scaling policies reason:
    # desired = current * (current_metric / target_metric)).
    current_fleet_size: int = 4
    # Utilization ceiling we don't want to forecast-exceed, expressed as a
    # CPU percentage (0-100). Lower = more conservative / more headroom.
    target_utilization_pct: float = 70.0
    forecast_horizon_hours: int = 24
    # How to size the guaranteed On-Demand baseline:
    # - "lower": 95% CI lower bound (aggressive Spot savings; risks dropping below
    #   expected capacity if Spot is reclaimed).
    # - "point": point forecast (covers expected load on On-Demand; Spot covers
    #   only the upper-bound tail uncertainty).
    baseline_mode: Literal["lower", "point"] = "lower"
    # Allow legacy model specs that still include `spot_price_avg` as an
    # exogenous input (persisted flat from the last observed hour).
    allow_persisted_spot_exog: bool = False

    def __post_init__(self) -> None:
        if self.baseline_mode not in ("lower", "point"):
            raise ValueError(f"baseline_mode must be 'lower' or 'point', got {self.baseline_mode!r}")
        if self.current_fleet_size < 1:
            raise ValueError("current_fleet_size must be >= 1")
        if not (0 < self.target_utilization_pct <= 100):
            raise ValueError("target_utilization_pct must be in (0, 100]")
        if self.forecast_horizon_hours < 1:
            raise ValueError("forecast_horizon_hours must be >= 1")


# --------------------------------------------------------------------------- #
# Load
# --------------------------------------------------------------------------- #
def load_model_spec(model_path: str) -> dict:
    """Loads the lightweight {order, seasonal_order, params, exog_columns}
    spec saved by Step 3 (NOT a full pickled SARIMAXResults — see that
    notebook's model-save section for why)."""
    with open(model_path, "rb") as f:
        return pickle.load(f)


def load_history(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    df.index.freq = "h"
    return df


# --------------------------------------------------------------------------- #
# Forecast
# --------------------------------------------------------------------------- #
def build_future_exog(
    history: pd.DataFrame,
    horizon: int,
    exog_columns: list[str] | None = None,
    allow_persisted_spot: bool = True,
) -> pd.DataFrame:
    """
    Builds the exog matrix for the next `horizon` hours after the end of
    `history`. Calendar columns (`hour_of_day`, `day_of_week`, `is_weekend`)
    are computed deterministically from timestamps and checked via
    `assert_no_leakage()`. `spot_price_avg` is only produced via persistence
    when `allow_persisted_spot=True`.
    """
    cols = list(exog_columns) if exog_columns is not None else ["spot_price_avg", "is_weekend"]
    non_spot_cols = [c for c in cols if c != "spot_price_avg"]
    if allow_persisted_spot:
        if non_spot_cols:
            assert_no_leakage(non_spot_cols)
        if "spot_price_avg" in cols:
            log.warning(
                "Using persisted-forward spot_price_avg as exogenous input; "
                "retrain without spot_price_avg for strict forecast-time cleanliness."
            )
    else:
        assert_no_leakage(cols)

    last_ts = history.index[-1]
    future_index = pd.date_range(last_ts + pd.Timedelta(hours=1), periods=horizon, freq="h")

    available = {
        "hour_of_day": future_index.hour.astype(int),
        "day_of_week": future_index.dayofweek.astype(int),
        "is_weekend": (future_index.dayofweek >= 5).astype(int),
        "spot_price_avg": float(history["spot_price_avg"].iloc[-1]),
    }

    data = {}
    for col in cols:
        if col not in available:
            raise ValueError(f"Unsupported future exog column: {col!r}")
        data[col] = available[col]

    return pd.DataFrame(data, index=future_index)


def forecast_cpu(
    history: pd.DataFrame,
    spec: dict,
    horizon: int,
    allow_persisted_spot: bool = False,
) -> tuple[pd.Series, pd.DataFrame]:
    """
    Reconstructs the SARIMAX model from the saved spec + full history, then
    forecasts `horizon` hours ahead. Returns (point_forecast, conf_int_df).

    Reconstruction (not re-optimization): `.smooth(params)` re-attaches the
    already-fitted parameters instantly instead of re-running the optimizer
    — this is the counterpart to the lightweight save in Step 3.
    """
    exog_cols = list(spec["exog_columns"])
    y = history["cpu_avg"]
    exog = history[exog_cols]

    future_exog = build_future_exog(
        history,
        horizon,
        exog_columns=exog_cols,
        allow_persisted_spot=allow_persisted_spot,
    )

    mod = sm.tsa.statespace.SARIMAX(
        y, exog=exog,
        order=spec["order"], seasonal_order=spec["seasonal_order"],
        enforce_stationarity=False, enforce_invertibility=False,
    )
    res = mod.smooth(spec["params"])

    forecast_obj = res.get_forecast(steps=horizon, exog=future_exog)

    point_forecast = forecast_obj.predicted_mean
    conf_int = forecast_obj.conf_int(alpha=0.05)
    conf_int.columns = ["cpu_lower", "cpu_upper"]

    # CPU utilization can't physically go below 0 or (practically) above
    # ~100 per instance-average; clip the forecast band to a sane range so
    # a wide/negative lower bound doesn't produce a nonsensical negative
    # instance-count downstream.
    point_forecast = point_forecast.clip(lower=0, upper=100)
    conf_int["cpu_lower"] = conf_int["cpu_lower"].clip(lower=0, upper=100)
    conf_int["cpu_upper"] = conf_int["cpu_upper"].clip(lower=0, upper=100)

    return point_forecast, conf_int


# --------------------------------------------------------------------------- #
# Capacity sizing
# --------------------------------------------------------------------------- #
def required_instances(forecast_cpu_pct: pd.Series, config: OptimizerConfig) -> pd.Series:
    """
    Converts a forecasted average-CPU-% series into a required-instance-count
    series, using the same proportional-scaling logic AWS target-tracking
    scaling policies use:

        desired = current_fleet_size * (forecast_cpu / target_utilization)

    Rounded UP (ceil) since partial instances aren't provisionable, and
    floored at 1 (never scale to zero — assumes some baseline capacity is
    always required; adjust if your workload can genuinely idle to 0).
    """
    raw = config.current_fleet_size * (forecast_cpu_pct / config.target_utilization_pct)
    return raw.apply(lambda v: max(1, int(np.ceil(v))))


# --------------------------------------------------------------------------- #
# Decision engine: On-Demand baseline vs Spot burst
# --------------------------------------------------------------------------- #
def build_schedule_from_forecast(
    point_forecast: pd.Series,
    conf_int: pd.DataFrame,
    last_spot_price: float,
    config: OptimizerConfig,
) -> pd.DataFrame:
    """
    Converts an already-computed CPU forecast + 95% confidence interval into
    a 24h On-Demand vs Spot provisioning schedule.
    """
    baseline_series = point_forecast if config.baseline_mode == "point" else conf_int["cpu_lower"]
    on_demand_needed = required_instances(baseline_series, config)
    total_needed_worst_case = required_instances(conf_int["cpu_upper"], config)
    spot_needed = (total_needed_worst_case - on_demand_needed).clip(lower=0)

    schedule = pd.DataFrame(
        {
            "cpu_forecast": point_forecast,
            "cpu_lower": conf_int["cpu_lower"],
            "cpu_upper": conf_int["cpu_upper"],
            "on_demand_count": on_demand_needed,
            "spot_count": spot_needed,
            "total_instances": on_demand_needed + spot_needed,
            "spot_price_assumed": float(last_spot_price),
        },
        index=point_forecast.index,
    )
    schedule.index.name = "timestamp"
    return schedule


def build_schedule(history: pd.DataFrame, spec: dict, config: OptimizerConfig) -> pd.DataFrame:
    """
    Produces the full 24h provisioning schedule.

    Decision rule:
      - `on_demand_count` is sized to either `cpu_lower` (`baseline_mode="lower"`,
        95% CI floor for maximum Spot usage) or `cpu_forecast`
        (`baseline_mode="point"`, covering expected load on On-Demand).
      - `spot_count` covers the remaining margin up to `cpu_upper` (95% CI
        upper bound), so losing Spot capacity only affects upside uncertainty.
    """
    point_forecast, conf_int = forecast_cpu(
        history,
        spec,
        config.forecast_horizon_hours,
        allow_persisted_spot=config.allow_persisted_spot_exog,
    )
    last_spot_price = float(history["spot_price_avg"].iloc[-1])
    return build_schedule_from_forecast(point_forecast, conf_int, last_spot_price, config)


# --------------------------------------------------------------------------- #
# Cost
# --------------------------------------------------------------------------- #
def price_schedule(schedule: pd.DataFrame, config: OptimizerConfig) -> pd.DataFrame:
    """
    Adds dollar-cost columns to a schedule produced by `build_schedule()`.

    NOTE: `spot_price_assumed` is the persisted-forward price from
    `build_future_exog()` (see module docstring) — actual future Spot
    prices will differ. Treat the savings figure here as an illustrative
    estimate of the *mechanism's* value (mixing Spot into a baseline saves
    money whenever Spot < On-Demand, which is true almost always by AWS
    design), not a guaranteed dollar forecast.
    """
    out = schedule.copy()

    out["on_demand_cost"] = out["on_demand_count"] * config.on_demand_price_per_hour
    out["spot_cost"] = out["spot_count"] * out["spot_price_assumed"]
    out["optimized_total_cost"] = out["on_demand_cost"] + out["spot_cost"]

    # Naive baseline: run ALL required capacity (worst-case total) as
    # On-Demand, with no Spot mixed in at all — the counterfactual this
    # decision engine is meant to beat.
    out["naive_all_on_demand_cost"] = out["total_instances"] * config.on_demand_price_per_hour

    out["savings"] = out["naive_all_on_demand_cost"] - out["optimized_total_cost"]
    out["savings_pct"] = (out["savings"] / out["naive_all_on_demand_cost"].replace(0, np.nan)) * 100

    return out


def summarize_savings(priced_schedule: pd.DataFrame) -> dict:
    total_optimized = priced_schedule["optimized_total_cost"].sum()
    total_naive = priced_schedule["naive_all_on_demand_cost"].sum()
    total_savings = total_naive - total_optimized
    pct_savings = (total_savings / total_naive * 100) if total_naive > 0 else 0.0

    return {
        "horizon_hours": len(priced_schedule),
        "naive_all_on_demand_cost": round(float(total_naive), 2),
        "optimized_cost": round(float(total_optimized), 2),
        "total_savings": round(float(total_savings), 2),
        "savings_pct": round(float(pct_savings), 2),
        "avg_on_demand_instances": round(float(priced_schedule["on_demand_count"].mean()), 2),
        "avg_spot_instances": round(float(priced_schedule["spot_count"].mean()), 2),
    }


# --------------------------------------------------------------------------- #
# Convenience: run the whole pipeline in one call
# --------------------------------------------------------------------------- #
def run_optimizer(
    csv_path: str | Path,
    model_path: str | Path | None = None,
    config: OptimizerConfig | None = None,
) -> tuple[pd.DataFrame, dict]:
    config = config or OptimizerConfig()
    resolved_model = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
    history = load_history(str(csv_path))
    spec = load_model_spec(str(resolved_model))
    schedule = build_schedule(history, spec, config)
    priced = price_schedule(schedule, config)
    summary = summarize_savings(priced)
    return priced, summary
