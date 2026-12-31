"""
cost_optimizer.py

Risk-aware Cost Optimization Decision Engine.

Turns a 24h SARIMAX CPU forecast into a concrete On-Demand vs Spot
provisioning schedule with:
  - Per-`(instance_type, availability_zone)` Spot selection when granular
    `spot_prices_hourly.csv` is available (falling back cleanly to the
    scalar `spot_price_avg` column for backwards compatibility).
  - Dynamic On-Demand rate resolution via `src/pricing/aws_pricing.py`
    (live AWS Price List API, static catalog estimate, or manual override).
  - Capacity guardrails: ASG `min_instances`/`max_instances` bounds,
    intra-hour `cpu_max` burst headroom, and hysteresis deadband to reduce
    hourly scaling churn.
  - Spot risk controls: economic cutoff when risk-adjusted Spot does not
    beat On-Demand by `min_spot_discount_pct`, maximum Spot exposure cap
    (`max_spot_fraction`), `p95` spike Cost-at-Risk, and 1:1 On-Demand
    interruption fallback reporting.
  - Explicit provenance tags (`cpu_source`, `spot_source`, `on_demand_source`,
    `is_simulated`) on schedules and summaries.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.data.contract import assert_no_leakage
from src.data.provenance import DataProvenance, SourceKind
from src.models.spot_forecaster import forecast_spot_prices
from src.pricing.aws_pricing import OnDemandQuote, resolve_on_demand_price

log = logging.getLogger(__name__)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "production" / "sarimax_cpu_model.pkl"


@dataclass(frozen=True)
class SpotTargetQuote:
    instance_type: str
    availability_zone: str
    spot_median: float
    spot_p95: float
    spot_max: float
    spike_rate: float
    risk_adjusted_spot_price: float
    on_demand_price: float
    expected_discount_pct: float
    spot_source: SourceKind
    on_demand_source: SourceKind


@dataclass
class OptimizerConfig:
    instance_type: str = "c5.xlarge"
    region: str = "us-east-1"
    availability_zone: str | None = None
    # When None, resolved dynamically via resolve_on_demand_price(instance_type, region).
    # When explicitly supplied, tagged as SourceKind.MANUAL_OVERRIDE unless
    # `on_demand_source` is explicitly provided.
    on_demand_price_per_hour: float | None = None
    on_demand_source: SourceKind | None = None
    current_fleet_size: int = 4
    target_utilization_pct: float = 70.0
    forecast_horizon_hours: int = 24
    baseline_mode: Literal["lower", "point"] = "lower"
    allow_persisted_spot_exog: bool = False

    # Capacity sizing guardrails
    min_instances: int = 1
    max_instances: int | None = None
    reserved_instances: int = 0
    savings_plan_discount_pct: float = 0.30
    burst_headroom_enabled: bool = True
    burst_headroom_pct: float = 0.0
    hysteresis_cpu_pct: float = 0.0

    # Spot risk & allocation controls
    max_spot_fraction: float = 0.65
    min_spot_discount_pct: float = 0.05
    spot_risk_weight: float = 0.5
    spot_az_count: int = 1
    use_live_aws_pricing: bool = False

    # Explicit provenance tags (populated automatically by run_optimizer / callers)
    cpu_source: SourceKind = SourceKind.MOCK_SIMULATED
    spot_source: SourceKind = SourceKind.PERSISTED_ESTIMATE
    _resolved_quote: OnDemandQuote | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.baseline_mode not in ("lower", "point"):
            raise ValueError(f"baseline_mode must be 'lower' or 'point', got {self.baseline_mode!r}")
        if self.current_fleet_size < 1:
            raise ValueError("current_fleet_size must be >= 1")
        if not (0 < self.target_utilization_pct <= 100):
            raise ValueError("target_utilization_pct must be in (0, 100]")
        if self.forecast_horizon_hours < 1:
            raise ValueError("forecast_horizon_hours must be >= 1")
        if self.min_instances < 1:
            raise ValueError("min_instances must be >= 1")
        if self.max_instances is not None and self.max_instances < self.min_instances:
            raise ValueError("max_instances must be >= min_instances")
        if self.reserved_instances < 0:
            raise ValueError("reserved_instances must be >= 0")
        if not (0.0 <= self.savings_plan_discount_pct < 1.0):
            raise ValueError("savings_plan_discount_pct must be in [0, 1)")
        if not (0.0 <= self.max_spot_fraction <= 1.0):
            raise ValueError("max_spot_fraction must be in [0, 1]")
        if not (0.0 <= self.min_spot_discount_pct < 1.0):
            raise ValueError("min_spot_discount_pct must be in [0, 1)")
        if self.spot_risk_weight < 0.0:
            raise ValueError("spot_risk_weight must be >= 0")
        if self.spot_az_count < 1:
            raise ValueError("spot_az_count must be >= 1")
        if self.hysteresis_cpu_pct < 0.0:
            raise ValueError("hysteresis_cpu_pct must be >= 0")
        if self.burst_headroom_pct < 0.0:
            raise ValueError("burst_headroom_pct must be >= 0")

        if self.on_demand_price_per_hour is None:
            quote = resolve_on_demand_price(
                self.instance_type,
                region=self.region,
                use_live_aws=self.use_live_aws_pricing,
                fallback_price=0.17,
            )
            self.on_demand_price_per_hour = quote.price_per_hour
            if self.on_demand_source is None:
                self.on_demand_source = quote.source
            self._resolved_quote = quote
        else:
            if self.on_demand_price_per_hour < 0:
                raise ValueError("on_demand_price_per_hour must be >= 0")
            if self.on_demand_source is None:
                self.on_demand_source = SourceKind.MANUAL_OVERRIDE


# --------------------------------------------------------------------------- #
# Load
# --------------------------------------------------------------------------- #
def load_model_spec(model_path: str | Path) -> dict:
    """Loads the lightweight {order, seasonal_order, params, exog_columns} spec."""
    with open(model_path, "rb") as f:
        return pickle.load(f)


def load_history(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    df.index.freq = "h"
    return df


def load_spot_targets(spot_csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(spot_csv_path, parse_dates=["timestamp"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values(["timestamp", "instance_type", "availability_zone"]).reset_index(drop=True)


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
    `history`. Calendar columns are checked via `assert_no_leakage()`.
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
        y,
        exog=exog,
        order=spec["order"],
        seasonal_order=spec["seasonal_order"],
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    res = mod.filter(spec["params"])

    forecast_obj = res.get_forecast(steps=horizon, exog=future_exog)
    point_forecast = forecast_obj.predicted_mean.clip(lower=0, upper=100)
    conf_int = forecast_obj.conf_int(alpha=0.05).clip(lower=0, upper=100)
    conf_int.columns = ["cpu_lower", "cpu_upper"]
    return point_forecast, conf_int


def forecast_with_champion(
    history: pd.DataFrame,
    model_type: str,
    artifact: Any,
    horizon: int = 24,
    metrics: dict[str, float] | None = None,
    allow_persisted_spot: bool = False,
) -> tuple[pd.Series, pd.DataFrame]:
    """
    Unified forecasting adapter supporting both SARIMAX and XGBoost champions
    loaded from the versioned model registry.
    """
    if model_type == "sarimax":
        return forecast_cpu(
            history,
            artifact,
            horizon=horizon,
            allow_persisted_spot=allow_persisted_spot,
        )
    if model_type == "xgboost":
        from src.models.xgboost_model import forecast_xgboost

        point = forecast_xgboost(artifact, history["cpu_avg"], horizon=horizon).clip(lower=0, upper=100)
        rmse = float((metrics or {}).get("cv_rmse") or (metrics or {}).get("test_rmse") or 4.0)
        half_width = 1.96 * max(0.5, rmse)
        conf_int = pd.DataFrame(
            {
                "cpu_lower": (point - half_width).clip(lower=0, upper=100),
                "cpu_upper": (point + half_width).clip(lower=0, upper=100),
            },
            index=point.index,
        )
        return point, conf_int
    raise ValueError(f"Unsupported champion model_type: {model_type!r}")


# --------------------------------------------------------------------------- #
# Per-(instance_type, AZ) Spot ranking & risk profiling
# --------------------------------------------------------------------------- #
def select_best_spot_target(
    spot_targets_df: pd.DataFrame,
    region: str = "us-east-1",
    instance_types: list[str] | None = None,
    availability_zones: list[str] | None = None,
    risk_weight: float = 0.5,
    lookback_hours: int = 168,
    use_live_aws_pricing: bool = False,
    manual_on_demand_override: float | None = None,
) -> tuple[SpotTargetQuote, pd.DataFrame]:
    """
    Ranks all `(instance_type, availability_zone)` Spot candidates by
    risk-adjusted Spot price (`median + risk_weight * (p95 - median)`) and
    returns `(best_quote, ranking_dataframe)`.
    """
    if spot_targets_df.empty:
        raise ValueError("spot_targets_df is empty; cannot select Spot target.")

    df = spot_targets_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    cutoff = df["timestamp"].max() - pd.Timedelta(hours=lookback_hours)
    df = df[df["timestamp"] >= cutoff]

    if instance_types:
        df = df[df["instance_type"].isin(instance_types)]
    if availability_zones:
        df = df[df["availability_zone"].isin(availability_zones)]
    else:
        # Ensure AZs match the requested AWS region (e.g. "us-east-1a" -> "us-east-1")
        region_matched = df[df["availability_zone"].astype(str).str.startswith(region)]
        if region_matched.empty:
            found_azs = sorted(df["availability_zone"].astype(str).unique().tolist())
            raise ValueError(
                f"No Spot pricing rows match region {region!r} (available AZs: {found_azs})."
            )
        df = region_matched
    if df.empty:
        raise ValueError("No Spot pricing rows match the requested instance_types/availability_zones.")

    rows = []
    for (itype, az), grp in df.groupby(["instance_type", "availability_zone"]):
        median_price = float(grp["spot_price_avg"].median())
        p95_price = float(grp["spot_price_max"].quantile(0.95))
        max_price = float(grp["spot_price_max"].max())
        spike_rate = float((grp["spot_price_max"] > 1.25 * max(median_price, 1e-6)).mean())
        risk_adj = median_price + risk_weight * max(0.0, p95_price - median_price)

        try:
            od_quote = resolve_on_demand_price(
                itype,
                region=region,
                manual_override=manual_on_demand_override,
                use_live_aws=use_live_aws_pricing,
            )
        except KeyError:
            log.warning("Skipping unlisted instance type %r in Spot ranking (no On-Demand rate).", itype)
            continue
        discount_pct = (
            ((od_quote.price_per_hour - risk_adj) / od_quote.price_per_hour) * 100.0
            if od_quote.price_per_hour > 0
            else 0.0
        )

        raw_source = str(grp["price_source"].iloc[-1]) if "price_source" in grp.columns else SourceKind.MOCK_SIMULATED.value
        try:
            spot_src = SourceKind(raw_source)
        except ValueError:
            spot_src = SourceKind.MOCK_SIMULATED

        rows.append(
            {
                "instance_type": itype,
                "availability_zone": az,
                "spot_median": round(median_price, 5),
                "spot_p95": round(p95_price, 5),
                "spot_max": round(max_price, 5),
                "spike_rate_pct": round(spike_rate * 100.0, 2),
                "risk_adjusted_spot_price": round(risk_adj, 5),
                "on_demand_price": round(od_quote.price_per_hour, 4),
                "expected_discount_pct": round(discount_pct, 2),
                "spot_source": spot_src.value,
                "on_demand_source": od_quote.source.value,
            }
        )

    if not rows:
        raise ValueError(f"No Spot candidates had valid On-Demand pricing for region {region!r}.")

    ranking = (
        pd.DataFrame(rows)
        .sort_values(["expected_discount_pct", "risk_adjusted_spot_price"], ascending=[False, True])
        .reset_index(drop=True)
    )
    top = ranking.iloc[0]
    best = SpotTargetQuote(
        instance_type=str(top["instance_type"]),
        availability_zone=str(top["availability_zone"]),
        spot_median=float(top["spot_median"]),
        spot_p95=float(top["spot_p95"]),
        spot_max=float(top["spot_max"]),
        spike_rate=float(top["spike_rate_pct"]) / 100.0,
        risk_adjusted_spot_price=float(top["risk_adjusted_spot_price"]),
        on_demand_price=float(top["on_demand_price"]),
        expected_discount_pct=float(top["expected_discount_pct"]),
        spot_source=SourceKind(str(top["spot_source"])),
        on_demand_source=SourceKind(str(top["on_demand_source"])),
    )
    return best, ranking


def select_diversified_spot_targets(
    spot_targets_df: pd.DataFrame,
    region: str = "us-east-1",
    instance_type: str | None = None,
    max_azs: int = 2,
    risk_weight: float = 0.5,
    lookback_hours: int = 168,
    use_live_aws_pricing: bool = False,
    manual_on_demand_override: float | None = None,
) -> tuple[SpotTargetQuote, list[dict[str, Any]], pd.DataFrame]:
    """
    Selects up to `max_azs` lowest risk-adjusted AZ pools for `instance_type`
    in `region`, allocating capacity weights inversely proportional to
    risk-adjusted price (capped at 60% per single AZ when >= 2 AZs qualify).
    Returns `(blended_quote, az_allocations, ranking_df)`.
    """
    _, ranking = select_best_spot_target(
        spot_targets_df,
        region=region,
        instance_types=[instance_type] if instance_type else None,
        risk_weight=risk_weight,
        lookback_hours=lookback_hours,
        use_live_aws_pricing=use_live_aws_pricing,
        manual_on_demand_override=manual_on_demand_override,
    )
    selected_rows = ranking.head(max(1, max_azs)).copy().reset_index(drop=True)
    if len(selected_rows) == 1:
        top = selected_rows.iloc[0]
        quote = SpotTargetQuote(
            instance_type=str(top["instance_type"]),
            availability_zone=str(top["availability_zone"]),
            spot_median=float(top["spot_median"]),
            spot_p95=float(top["spot_p95"]),
            spot_max=float(top["spot_max"]),
            spike_rate=float(top["spike_rate_pct"]) / 100.0,
            risk_adjusted_spot_price=float(top["risk_adjusted_spot_price"]),
            on_demand_price=float(top["on_demand_price"]),
            expected_discount_pct=float(top["expected_discount_pct"]),
            spot_source=SourceKind(str(top["spot_source"])),
            on_demand_source=SourceKind(str(top["on_demand_source"])),
        )
        allocs = [
            {
                "instance_type": quote.instance_type,
                "availability_zone": quote.availability_zone,
                "weight": 1.0,
                "share_pct": 100.0,
                "spot_median": quote.spot_median,
                "spot_p95": quote.spot_p95,
                "risk_adjusted_spot_price": quote.risk_adjusted_spot_price,
            }
        ]
        return quote, allocs, ranking

    # Inverse-price weighting with single-AZ concentration cap (<= 60%)
    inv = 1.0 / np.maximum(selected_rows["risk_adjusted_spot_price"].astype(float).values, 1e-5)
    weights = inv / inv.sum()
    if len(weights) >= 2:
        weights = np.minimum(weights, 0.60)
        weights = weights / weights.sum()

    blended_median = float(np.sum(weights * selected_rows["spot_median"].astype(float).values))
    # Splitting across independent AZs dampens synchronized tail spike magnitude
    weighted_p95 = float(np.sum(weights * selected_rows["spot_p95"].astype(float).values))
    diversified_p95 = blended_median + (weighted_p95 - blended_median) * float(np.sqrt(np.sum(weights**2)))
    blended_max = float(np.sum(weights * selected_rows["spot_max"].astype(float).values))
    blended_spike_rate = float(np.sum(weights * (selected_rows["spike_rate_pct"].astype(float).values / 100.0)))
    blended_risk_adj = blended_median + risk_weight * max(0.0, diversified_p95 - blended_median)

    od_price = float(selected_rows["on_demand_price"].iloc[0])
    disc_pct = ((od_price - blended_risk_adj) / od_price * 100.0) if od_price > 0 else 0.0
    az_label = " + ".join(str(az) for az in selected_rows["availability_zone"].tolist())
    quote = SpotTargetQuote(
        instance_type=str(selected_rows["instance_type"].iloc[0]),
        availability_zone=az_label,
        spot_median=round(blended_median, 5),
        spot_p95=round(diversified_p95, 5),
        spot_max=round(blended_max, 5),
        spike_rate=round(blended_spike_rate, 4),
        risk_adjusted_spot_price=round(blended_risk_adj, 5),
        on_demand_price=od_price,
        expected_discount_pct=round(disc_pct, 2),
        spot_source=SourceKind(str(selected_rows["spot_source"].iloc[0])),
        on_demand_source=SourceKind(str(selected_rows["on_demand_source"].iloc[0])),
    )
    allocs = [
        {
            "instance_type": str(row["instance_type"]),
            "availability_zone": str(row["availability_zone"]),
            "weight": round(float(w), 4),
            "share_pct": round(float(w) * 100.0, 1),
            "spot_median": float(row["spot_median"]),
            "spot_p95": float(row["spot_p95"]),
            "risk_adjusted_spot_price": float(row["risk_adjusted_spot_price"]),
        }
        for row, w in zip(selected_rows.to_dict(orient="records"), weights)
    ]
    return quote, allocs, ranking


def estimate_burst_headroom_pct(history: pd.DataFrame, lookback_hours: int = 168) -> float:
    """
    Estimates intra-hour burst headroom from `cpu_max - cpu_avg` (90th
    percentile * 0.5, capped at 15 percentage points) so sizing respects
    intra-hour spikes rather than hourly averages alone.
    """
    if "cpu_max" not in history.columns or "cpu_avg" not in history.columns or history.empty:
        return 0.0
    tail = history.iloc[-lookback_hours:]
    spread = (tail["cpu_max"] - tail["cpu_avg"]).clip(lower=0.0)
    if spread.empty:
        return 0.0
    return float(min(15.0, round(0.5 * float(spread.quantile(0.90)), 2)))


# --------------------------------------------------------------------------- #
# Capacity sizing with min/max bounds & hysteresis
# --------------------------------------------------------------------------- #
def required_instances(forecast_cpu_pct: pd.Series, config: OptimizerConfig) -> pd.Series:
    """
    Converts a forecasted CPU-% series into required instance counts:
        desired = current_fleet_size * ((forecast_cpu + burst_headroom) / target_utilization)
    Bounded by `[config.min_instances, config.max_instances]`.
    """
    effective_cpu = (forecast_cpu_pct + config.burst_headroom_pct).clip(lower=0.0, upper=100.0)
    raw = config.current_fleet_size * (effective_cpu / config.target_utilization_pct)

    def _clamp(val: float) -> int:
        count = max(config.min_instances, int(np.ceil(val)))
        if config.max_instances is not None:
            count = min(config.max_instances, count)
        return count

    return raw.apply(_clamp)


def apply_sizing_hysteresis(
    desired_counts: pd.Series,
    driver_cpu_pct: pd.Series,
    config: OptimizerConfig,
    initial_count: int | None = None,
) -> pd.Series:
    """
    Smooths small hour-to-hour scaling oscillations: keeps the previous hour's
    count unless either (a) `driver_cpu_pct` moved by >= `hysteresis_cpu_pct`
    from the last scaling trigger, or (b) keeping the previous count would
    exceed `target_utilization_pct` (scale-up safety override).
    """
    if config.hysteresis_cpu_pct <= 0.0 or desired_counts.empty:
        return desired_counts

    out = []
    if initial_count is not None:
        prev_count = initial_count
        # Implied CPU utilization corresponding to `initial_count` so a large
        # drop from current fleet size at hour 0 is not suppressed by hysteresis.
        anchor_cpu = max(
            0.0,
            (config.target_utilization_pct * prev_count / config.current_fleet_size)
            - config.burst_headroom_pct,
        )
    else:
        prev_count = int(desired_counts.iloc[0])
        anchor_cpu = float(driver_cpu_pct.iloc[0])

    for ts, target_cnt in desired_counts.items():
        cpu_val = float(driver_cpu_pct.loc[ts])
        effective_cpu = min(100.0, cpu_val + config.burst_headroom_pct)
        projected_util_at_prev = (
            (config.current_fleet_size * effective_cpu) / max(1, prev_count)
        )
        unsafe_to_hold = (
            target_cnt > prev_count and projected_util_at_prev > config.target_utilization_pct
        )
        moved_enough = abs(cpu_val - anchor_cpu) >= config.hysteresis_cpu_pct

        if unsafe_to_hold or moved_enough:
            chosen = int(target_cnt)
            if chosen != prev_count:
                anchor_cpu = cpu_val
            prev_count = chosen
        else:
            chosen = prev_count
        out.append(chosen)

    return pd.Series(out, index=desired_counts.index, dtype=int)


# --------------------------------------------------------------------------- #
# Decision engine: On-Demand baseline vs Spot burst with risk controls
# --------------------------------------------------------------------------- #
def build_schedule_from_forecast(
    point_forecast: pd.Series,
    conf_int: pd.DataFrame,
    last_spot_price: float,
    config: OptimizerConfig,
    spot_p95_price: float | None = None,
    spot_risk_adjusted_price: float | None = None,
    selected_instance_type: str | None = None,
    selected_az: str | None = None,
    spot_price_forecast: pd.Series | None = None,
    spot_p95_forecast: pd.Series | None = None,
    spot_forecast_method: str = "trailing_quantile",
) -> pd.DataFrame:
    """
    Produces a 24h provisioning schedule enforcing:
      - `min_instances` / `max_instances` bounds
      - optional `hysteresis_cpu_pct` deadband
      - `max_spot_fraction` Spot exposure cap (protecting core On-Demand floor)
      - per-hour economic cutoff when risk-adjusted Spot does not beat
        On-Demand by `min_spot_discount_pct`
    """
    baseline_cpu = point_forecast if config.baseline_mode == "point" else conf_int["cpu_lower"]
    on_demand_raw = required_instances(baseline_cpu, config)
    total_raw = required_instances(conf_int["cpu_upper"], config)

    on_demand_bounded = apply_sizing_hysteresis(
        on_demand_raw, baseline_cpu, config, initial_count=config.current_fleet_size
    )
    total_needed = apply_sizing_hysteresis(
        total_raw, conf_int["cpu_upper"], config, initial_count=config.current_fleet_size
    )
    total_needed = pd.Series(
        np.maximum(total_needed.values, on_demand_bounded.values),
        index=point_forecast.index,
        dtype=int,
    )

    if spot_price_forecast is not None:
        spot_p50_series = (
            spot_price_forecast.reindex(point_forecast.index)
            .fillna(float(last_spot_price))
            .astype(float)
        )
    else:
        spot_p50_series = pd.Series(float(last_spot_price), index=point_forecast.index, dtype=float)

    scalar_p95 = float(spot_p95_price) if spot_p95_price is not None else float(last_spot_price)
    if spot_p95_forecast is not None:
        spot_p95_series = (
            spot_p95_forecast.reindex(point_forecast.index)
            .fillna(scalar_p95)
            .astype(float)
        )
        spot_p95_series = pd.Series(
            np.maximum(spot_p95_series.values, spot_p50_series.values),
            index=point_forecast.index,
            dtype=float,
        )
    elif spot_price_forecast is not None:
        spot_p95_series = pd.Series(
            np.maximum(scalar_p95, spot_p50_series.values),
            index=point_forecast.index,
            dtype=float,
        )
    else:
        spot_p95_series = pd.Series(scalar_p95, index=point_forecast.index, dtype=float)

    if spot_price_forecast is None and spot_p95_forecast is None and spot_risk_adjusted_price is not None:
        risk_adj_series = pd.Series(float(spot_risk_adjusted_price), index=point_forecast.index, dtype=float)
    else:
        risk_adj_series = spot_p50_series + config.spot_risk_weight * (
            spot_p95_series - spot_p50_series
        ).clip(lower=0.0)

    od_rate = float(config.on_demand_price_per_hour or 0.0)
    max_eligible_spot_price = od_rate * (1.0 - config.min_spot_discount_pct)
    economic_cutoff_mask = risk_adj_series >= max_eligible_spot_price

    raw_spot = (total_needed - on_demand_bounded).clip(lower=0)
    max_spot_allowed = np.floor(total_needed * config.max_spot_fraction).astype(int)
    capped_spot = np.minimum(raw_spot.values, max_spot_allowed.values)
    spot_vals = np.where(economic_cutoff_mask.values, 0, capped_spot)
    spot_final = pd.Series(spot_vals, index=point_forecast.index, dtype=int)
    on_demand_final = total_needed - spot_final

    non_cutoff_mode = (
        "mixed_spot_on_demand"
        if (spot_final[~economic_cutoff_mask] > 0).any()
        else "baseline_only_on_demand"
    )
    alloc_modes = np.where(
        economic_cutoff_mask.values,
        "economic_cutoff_on_demand",
        non_cutoff_mode,
    )

    od_source = config.on_demand_source or SourceKind.STATIC_CATALOG_ESTIMATE
    is_sim = not (
        config.cpu_source.is_live_aws
        and config.spot_source.is_live_aws
        and od_source.is_live_aws
    )

    schedule = pd.DataFrame(
        {
            "cpu_forecast": point_forecast,
            "cpu_lower": conf_int["cpu_lower"],
            "cpu_upper": conf_int["cpu_upper"],
            "on_demand_count": on_demand_final,
            "spot_count": spot_final,
            "total_instances": total_needed,
            "instance_type": selected_instance_type or config.instance_type,
            "availability_zone": selected_az or (config.availability_zone or "region-aggregate"),
            "spot_price_assumed": spot_p50_series,
            "spot_price_p95": spot_p95_series,
            "spot_price_risk_adjusted": risk_adj_series,
            "spot_forecast_method": spot_forecast_method,
            "on_demand_price_per_hour": od_rate,
            "allocation_mode": alloc_modes,
            "cpu_source": config.cpu_source.value,
            "spot_source": config.spot_source.value,
            "on_demand_source": od_source.value,
            "is_simulated": is_sim,
        },
        index=point_forecast.index,
    )
    schedule.index.name = "timestamp"
    return schedule


def build_schedule(
    history: pd.DataFrame,
    spec: dict,
    config: OptimizerConfig,
    spot_targets_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Produces the full 24h provisioning schedule from history, model spec,
    and optional granular `spot_targets_df`.
    """
    point_forecast, conf_int = forecast_cpu(
        history,
        spec,
        config.forecast_horizon_hours,
        allow_persisted_spot=config.allow_persisted_spot_exog,
    )

    effective_config = config
    if config.burst_headroom_enabled and config.burst_headroom_pct == 0.0:
        headroom = estimate_burst_headroom_pct(history)
        if headroom > 0.0:
            effective_config = OptimizerConfig(
                instance_type=config.instance_type,
                region=config.region,
                availability_zone=config.availability_zone,
                on_demand_price_per_hour=config.on_demand_price_per_hour,
                on_demand_source=config.on_demand_source,
                current_fleet_size=config.current_fleet_size,
                target_utilization_pct=config.target_utilization_pct,
                forecast_horizon_hours=config.forecast_horizon_hours,
                baseline_mode=config.baseline_mode,
                allow_persisted_spot_exog=config.allow_persisted_spot_exog,
                min_instances=config.min_instances,
                max_instances=config.max_instances,
                burst_headroom_enabled=config.burst_headroom_enabled,
                burst_headroom_pct=headroom,
                hysteresis_cpu_pct=config.hysteresis_cpu_pct,
                max_spot_fraction=config.max_spot_fraction,
                min_spot_discount_pct=config.min_spot_discount_pct,
                spot_risk_weight=config.spot_risk_weight,
                spot_az_count=config.spot_az_count,
                reserved_instances=config.reserved_instances,
                savings_plan_discount_pct=config.savings_plan_discount_pct,
                use_live_aws_pricing=config.use_live_aws_pricing,
                cpu_source=config.cpu_source,
                spot_source=config.spot_source,
            )

    if spot_targets_df is not None and not spot_targets_df.empty:
        manual_od = (
            effective_config.on_demand_price_per_hour
            if effective_config.on_demand_source == SourceKind.MANUAL_OVERRIDE
            else None
        )
        try:
            best_target, _ = select_best_spot_target(
                spot_targets_df,
                region=effective_config.region,
                instance_types=[effective_config.instance_type] if effective_config.instance_type else None,
                availability_zones=[effective_config.availability_zone] if effective_config.availability_zone else None,
                risk_weight=effective_config.spot_risk_weight,
                use_live_aws_pricing=effective_config.use_live_aws_pricing,
                manual_on_demand_override=manual_od,
            )
            effective_config.on_demand_price_per_hour = best_target.on_demand_price
            effective_config.on_demand_source = best_target.on_demand_source
            effective_config.spot_source = best_target.spot_source
            target_hist = spot_targets_df[
                (spot_targets_df["instance_type"] == best_target.instance_type)
                & (spot_targets_df["availability_zone"] == best_target.availability_zone)
            ]
            spot_fc = forecast_spot_prices(target_hist, horizon=effective_config.forecast_horizon_hours)
            return build_schedule_from_forecast(
                point_forecast,
                conf_int,
                last_spot_price=best_target.spot_median,
                config=effective_config,
                spot_p95_price=best_target.spot_p95,
                spot_risk_adjusted_price=best_target.risk_adjusted_spot_price,
                selected_instance_type=best_target.instance_type,
                selected_az=best_target.availability_zone,
                spot_price_forecast=spot_fc.p50,
                spot_p95_forecast=spot_fc.p95,
                spot_forecast_method=spot_fc.method,
            )
        except ValueError as exc:
            log.warning("Granular Spot target selection skipped (%s); using scalar fallback.", exc)

    # Backwards-compatible scalar path using `cloud_metrics_hourly.csv`
    spot_fc = forecast_spot_prices(history, horizon=effective_config.forecast_horizon_hours)
    tail = history.iloc[-min(len(history), 168) :]
    spot_median = float(tail["spot_price_avg"].median())
    spot_p95 = float(tail["spot_price_max"].quantile(0.95)) if "spot_price_max" in tail.columns else spot_median
    risk_adj = spot_median + effective_config.spot_risk_weight * max(0.0, spot_p95 - spot_median)
    return build_schedule_from_forecast(
        point_forecast,
        conf_int,
        last_spot_price=spot_median,
        config=effective_config,
        spot_p95_price=spot_p95,
        spot_risk_adjusted_price=risk_adj,
        spot_price_forecast=spot_fc.p50 if spot_fc.method == "xgboost_quantile" else None,
        spot_p95_forecast=spot_fc.p95 if spot_fc.method == "xgboost_quantile" else None,
        spot_forecast_method=spot_fc.method,
    )


# --------------------------------------------------------------------------- #
# Cost & Risk Evaluation
# --------------------------------------------------------------------------- #
def price_schedule(schedule: pd.DataFrame, config: OptimizerConfig) -> pd.DataFrame:
    """Adds dollar-cost, Savings Plan commitment, p95 spike Cost-at-Risk, and fallback columns."""
    out = schedule.copy()
    if "on_demand_price_per_hour" in out.columns:
        od_rate = out["on_demand_price_per_hour"].astype(float)
    else:
        od_rate = float(config.on_demand_price_per_hour or 0.0)
        out["on_demand_price_per_hour"] = od_rate

    reserved_cap = int(max(0, config.reserved_instances))
    sp_discount = float(config.savings_plan_discount_pct)
    reserved_covered = np.minimum(out["on_demand_count"].astype(int), reserved_cap)
    flex_od = (out["on_demand_count"].astype(int) - reserved_covered).clip(lower=0)
    sp_rate = od_rate * (1.0 - sp_discount)

    out["reserved_covered_count"] = reserved_covered
    out["on_demand_flex_count"] = flex_od
    out["reserved_cost"] = reserved_covered * sp_rate
    out["on_demand_cost"] = flex_od * od_rate
    out["spot_cost"] = out["spot_count"] * out["spot_price_assumed"]
    out["spot_cost_p95"] = out["spot_count"] * out.get("spot_price_p95", out["spot_price_assumed"])
    out["risk_adjusted_spot_cost"] = out["spot_count"] * out.get(
        "spot_price_risk_adjusted", out["spot_price_assumed"]
    )
    out["optimized_total_cost"] = out["reserved_cost"] + out["on_demand_cost"] + out["spot_cost"]
    out["p95_spike_total_cost"] = out["reserved_cost"] + out["on_demand_cost"] + out["spot_cost_p95"]
    out["risk_adjusted_total_cost"] = (
        out["reserved_cost"] + out["on_demand_cost"] + out["risk_adjusted_spot_cost"]
    )

    # Naive baseline & 1:1 Spot interruption fallback cost (identical upper bound)
    out["naive_all_on_demand_cost"] = out["total_instances"] * od_rate
    out["interruption_fallback_cost"] = out["total_instances"] * od_rate

    out["savings"] = out["naive_all_on_demand_cost"] - out["optimized_total_cost"]
    out["risk_adjusted_savings"] = (
        out["naive_all_on_demand_cost"] - out["risk_adjusted_total_cost"]
    )
    out["savings_pct"] = (
        out["savings"] / out["naive_all_on_demand_cost"].replace(0, np.nan)
    ) * 100
    return out


def summarize_savings(priced_schedule: pd.DataFrame) -> dict:
    total_optimized = float(priced_schedule["optimized_total_cost"].sum())
    total_naive = float(priced_schedule["naive_all_on_demand_cost"].sum())
    total_savings = total_naive - total_optimized
    pct_savings = (total_savings / total_naive * 100.0) if total_naive > 0 else 0.0

    total_instances_sum = float(priced_schedule["total_instances"].sum())
    total_spot_sum = float(priced_schedule["spot_count"].sum())
    spot_exposure_pct = (total_spot_sum / total_instances_sum * 100.0) if total_instances_sum > 0 else 0.0
    total_reserved_cost = float(priced_schedule.get("reserved_cost", 0.0).sum()) if "reserved_cost" in priced_schedule.columns else 0.0
    avg_reserved = (
        float(priced_schedule["reserved_covered_count"].mean())
        if "reserved_covered_count" in priced_schedule.columns
        else 0.0
    )

    p95_total = float(priced_schedule.get("p95_spike_total_cost", priced_schedule["optimized_total_cost"]).sum())
    risk_adj_savings = float(
        priced_schedule.get("risk_adjusted_savings", priced_schedule["savings"]).sum()
    )
    fallback_total = float(
        priced_schedule.get("interruption_fallback_cost", priced_schedule["naive_all_on_demand_cost"]).sum()
    )
    cutoff_hours = int((priced_schedule.get("allocation_mode", "") == "economic_cutoff_on_demand").sum())

    return {
        "horizon_hours": len(priced_schedule),
        "naive_all_on_demand_cost": round(total_naive, 2),
        "optimized_cost": round(total_optimized, 2),
        "total_reserved_cost": round(total_reserved_cost, 2),
        "total_savings": round(total_savings, 2),
        "savings_pct": round(pct_savings, 2),
        "avg_on_demand_instances": round(float(priced_schedule["on_demand_count"].mean()), 2),
        "avg_reserved_instances": round(avg_reserved, 2),
        "avg_spot_instances": round(float(priced_schedule["spot_count"].mean()), 2),
        "spot_exposure_pct": round(spot_exposure_pct, 1),
        "p95_spike_total_cost": round(p95_total, 2),
        "interruption_fallback_total_cost": round(fallback_total, 2),
        "risk_adjusted_savings": round(risk_adj_savings, 2),
        "economic_cutoff_hours": cutoff_hours,
        "selected_instance_type": str(priced_schedule["instance_type"].iloc[0])
        if "instance_type" in priced_schedule.columns
        else "unknown",
        "selected_availability_zone": str(priced_schedule["availability_zone"].iloc[0])
        if "availability_zone" in priced_schedule.columns
        else "unknown",
        "cpu_source": str(priced_schedule["cpu_source"].iloc[0])
        if "cpu_source" in priced_schedule.columns
        else SourceKind.MOCK_SIMULATED.value,
        "spot_source": str(priced_schedule["spot_source"].iloc[0])
        if "spot_source" in priced_schedule.columns
        else SourceKind.PERSISTED_ESTIMATE.value,
        "on_demand_source": str(priced_schedule["on_demand_source"].iloc[0])
        if "on_demand_source" in priced_schedule.columns
        else SourceKind.STATIC_CATALOG_ESTIMATE.value,
        "is_simulated": bool(priced_schedule["is_simulated"].iloc[0])
        if "is_simulated" in priced_schedule.columns
        else True,
        "spot_forecast_method": str(priced_schedule["spot_forecast_method"].iloc[0])
        if "spot_forecast_method" in priced_schedule.columns
        else "trailing_quantile",
    }


# --------------------------------------------------------------------------- #
# Convenience: run the whole pipeline in one call
# --------------------------------------------------------------------------- #
def run_optimizer(
    csv_path: str | Path,
    model_path: str | Path | None = None,
    config: OptimizerConfig | None = None,
    spot_csv_path: str | Path | None = None,
    provenance_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    config = config or OptimizerConfig()
    csv_p = Path(csv_path)
    resolved_model = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH

    prov_file = Path(provenance_path) if provenance_path else (csv_p.parent / "ingestion_metadata.json")
    if prov_file.exists():
        prov = DataProvenance.load(prov_file)
        config.cpu_source = prov.cpu_source
        config.spot_source = prov.spot_source

    spot_df = None
    spot_file = Path(spot_csv_path) if spot_csv_path else (csv_p.parent / "spot_prices_hourly.csv")
    if spot_file.exists():
        spot_df = load_spot_targets(spot_file)

    history = load_history(csv_p)
    spec = load_model_spec(resolved_model)
    schedule = build_schedule(history, spec, config, spot_targets_df=spot_df)
    priced = price_schedule(schedule, config)
    summary = summarize_savings(priced)
    return priced, summary


def run_rolling_backtest(
    history: pd.DataFrame,
    model_type: str,
    artifact: Any,
    config: OptimizerConfig,
    spot_targets_df: pd.DataFrame | None = None,
    metrics: dict[str, float] | None = None,
    window_days: int = 14,
    horizon_hours: int = 24,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Replays daily non-overlapping 24h forecast + optimization decisions across
    trailing historical days (`history`) without future leakage, comparing planned
    costs against realized historical Spot prices and observed CPU load.
    """
    min_train_hours = 48
    max_eval_hours = max(horizon_hours, len(history) - min_train_hours)
    requested_hours = min(max_eval_hours, window_days * horizon_hours)
    n_days = max(1, requested_hours // horizon_hours)
    eval_start = max(min_train_hours, len(history) - n_days * horizon_hours)

    exog_cols = list(artifact.get("exog_columns", [])) if isinstance(artifact, dict) else []
    allow_spot = "spot_price_avg" in exog_cols

    # Fast exact single-pass Kalman filter when SARIMAX uses leakage-free known-future calendar exog
    res_filtered = None
    if model_type == "sarimax" and not allow_spot:
        mod_full = sm.tsa.statespace.SARIMAX(
            history["cpu_avg"],
            exog=history[exog_cols] if exog_cols else None,
            order=artifact["order"],
            seasonal_order=artifact["seasonal_order"],
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        res_filtered = mod_full.filter(artifact["params"])

    daily_rows: list[dict[str, Any]] = []
    hourly_maes: list[float] = []

    for day_idx in range(n_days):
        origin_idx = eval_start + day_idx * horizon_hours
        block_end = min(len(history), origin_idx + horizon_hours)
        if block_end - origin_idx < 12:
            break

        hist_slice = history.iloc[:origin_idx]
        actual_block = history.iloc[origin_idx:block_end]
        block_h = len(actual_block)

        eff_cfg = OptimizerConfig(
            instance_type=config.instance_type,
            region=config.region,
            availability_zone=config.availability_zone,
            on_demand_price_per_hour=config.on_demand_price_per_hour,
            on_demand_source=config.on_demand_source,
            current_fleet_size=config.current_fleet_size,
            target_utilization_pct=config.target_utilization_pct,
            forecast_horizon_hours=block_h,
            baseline_mode=config.baseline_mode,
            allow_persisted_spot_exog=allow_spot,
            min_instances=config.min_instances,
            max_instances=config.max_instances,
            reserved_instances=config.reserved_instances,
            savings_plan_discount_pct=config.savings_plan_discount_pct,
            burst_headroom_enabled=config.burst_headroom_enabled,
            burst_headroom_pct=(
                estimate_burst_headroom_pct(hist_slice) if config.burst_headroom_enabled else 0.0
            ),
            hysteresis_cpu_pct=config.hysteresis_cpu_pct,
            max_spot_fraction=config.max_spot_fraction,
            min_spot_discount_pct=config.min_spot_discount_pct,
            spot_risk_weight=config.spot_risk_weight,
            spot_az_count=config.spot_az_count,
            cpu_source=config.cpu_source,
            spot_source=config.spot_source,
        )

        if res_filtered is not None:
            pred_obj = res_filtered.get_prediction(start=origin_idx, end=block_end - 1, dynamic=0)
            point_fc = pred_obj.predicted_mean.clip(lower=0, upper=100)
            conf_int = pred_obj.conf_int(alpha=0.05).clip(lower=0, upper=100)
            conf_int.columns = ["cpu_lower", "cpu_upper"]
        else:
            point_fc, conf_int = forecast_with_champion(
                hist_slice,
                model_type=model_type,
                artifact=artifact,
                horizon=block_h,
                metrics=metrics,
                allow_persisted_spot=allow_spot,
            )

        # Past-only Spot price estimate up to origin_idx
        origin_ts = hist_slice.index.max()
        selected_itype = eff_cfg.instance_type
        selected_az = eff_cfg.availability_zone
        spot_median = float(hist_slice["spot_price_avg"].iloc[-min(len(hist_slice), 168) :].median())
        spot_p95 = float(
            hist_slice["spot_price_max"].iloc[-min(len(hist_slice), 168) :].quantile(0.95)
        ) if "spot_price_max" in hist_slice.columns else spot_median
        spot_risk_adj = spot_median + eff_cfg.spot_risk_weight * max(0.0, spot_p95 - spot_median)

        past_spot_df = None
        if spot_targets_df is not None and not spot_targets_df.empty:
            ts_col = pd.to_datetime(spot_targets_df["timestamp"], utc=True)
            past_spot_df = spot_targets_df[ts_col <= origin_ts]
            if not past_spot_df.empty:
                try:
                    manual_od = (
                        eff_cfg.on_demand_price_per_hour
                        if eff_cfg.on_demand_source == SourceKind.MANUAL_OVERRIDE
                        else None
                    )
                    if eff_cfg.spot_az_count > 1:
                        best_t, _, _ = select_diversified_spot_targets(
                            past_spot_df,
                            region=eff_cfg.region,
                            instance_type=eff_cfg.instance_type,
                            max_azs=eff_cfg.spot_az_count,
                            risk_weight=eff_cfg.spot_risk_weight,
                            manual_on_demand_override=manual_od,
                        )
                    else:
                        best_t, _ = select_best_spot_target(
                            past_spot_df,
                            region=eff_cfg.region,
                            instance_types=[eff_cfg.instance_type],
                            risk_weight=eff_cfg.spot_risk_weight,
                            manual_on_demand_override=manual_od,
                        )
                    selected_itype = best_t.instance_type
                    selected_az = best_t.availability_zone
                    spot_median = best_t.spot_median
                    spot_p95 = best_t.spot_p95
                    spot_risk_adj = best_t.risk_adjusted_spot_price
                except ValueError:
                    pass

        schedule = build_schedule_from_forecast(
            point_fc,
            conf_int,
            last_spot_price=spot_median,
            config=eff_cfg,
            spot_p95_price=spot_p95,
            spot_risk_adjusted_price=spot_risk_adj,
            selected_instance_type=selected_itype,
            selected_az=selected_az,
            spot_forecast_method="trailing_quantile",
        )
        priced = price_schedule(schedule, eff_cfg)

        # Realized evaluation against untouched actual_block
        actual_spot_series = actual_block["spot_price_avg"].astype(float).values
        if spot_targets_df is not None and not spot_targets_df.empty and selected_az:
            az_list = [az.strip() for az in str(selected_az).split("+")]
            block_spot = spot_targets_df[
                (spot_targets_df["instance_type"] == selected_itype)
                & (spot_targets_df["availability_zone"].isin(az_list))
            ]
            if not block_spot.empty:
                pivot_s = block_spot.groupby("timestamp")["spot_price_avg"].mean().reindex(actual_block.index)
                if not pivot_s.isna().all():
                    actual_spot_series = pivot_s.ffill().bfill().astype(float).values

        realized_spot_cost = float(np.sum(priced["spot_count"].astype(float).values * actual_spot_series))
        realized_total_cost = float(priced["reserved_cost"].sum() + priced["on_demand_cost"].sum() + realized_spot_cost)
        naive_cost = float(priced["naive_all_on_demand_cost"].sum())
        planned_cost = float(priced["optimized_total_cost"].sum())
        p95_cost = float(priced["p95_spike_total_cost"].sum())
        realized_savings = naive_cost - realized_total_cost

        actual_cpu = actual_block["cpu_avg"].astype(float).values
        planned_instances = np.maximum(1.0, priced["total_instances"].astype(float).values)
        realized_per_inst_cpu = actual_cpu * (eff_cfg.current_fleet_size / planned_instances)
        sla_breach_hours = int(np.sum(realized_per_inst_cpu > eff_cfg.target_utilization_pct))
        saturation_hours = int(np.sum(realized_per_inst_cpu >= 98.0))
        day_mae = float(np.mean(np.abs(actual_cpu - point_fc.values)))
        hourly_maes.append(day_mae)

        total_inst = float(priced["total_instances"].sum())
        spot_pct = (float(priced["spot_count"].sum()) / total_inst * 100.0) if total_inst > 0 else 0.0
        cutoff_h = int((priced["allocation_mode"] == "economic_cutoff_on_demand").sum())

        daily_rows.append(
            {
                "day_index": day_idx + 1,
                "date": str(actual_block.index[0])[:10],
                "hours": block_h,
                "all_on_demand_cost": round(naive_cost, 2),
                "planned_optimized_cost": round(planned_cost, 2),
                "realized_optimized_cost": round(realized_total_cost, 2),
                "p95_spike_cost": round(p95_cost, 2),
                "realized_savings": round(realized_savings, 2),
                "realized_savings_pct": round((realized_savings / naive_cost * 100.0) if naive_cost > 0 else 0.0, 2),
                "avg_instances": round(float(priced["total_instances"].mean()), 2),
                "spot_exposure_pct": round(spot_pct, 1),
                "cutoff_hours": cutoff_h,
                "sla_breach_hours": sla_breach_hours,
                "saturation_hours": saturation_hours,
                "cpu_mae": round(day_mae, 3),
            }
        )

    df_out = pd.DataFrame(daily_rows)
    total_od = float(df_out["all_on_demand_cost"].sum()) if not df_out.empty else 0.0
    total_realized = float(df_out["realized_optimized_cost"].sum()) if not df_out.empty else 0.0
    total_planned = float(df_out["planned_optimized_cost"].sum()) if not df_out.empty else 0.0
    total_sav = total_od - total_realized
    summary = {
        "days_evaluated": int(len(df_out)),
        "total_hours": int(df_out["hours"].sum()) if not df_out.empty else 0,
        "total_all_on_demand_cost": round(total_od, 2),
        "total_planned_cost": round(total_planned, 2),
        "total_realized_cost": round(total_realized, 2),
        "total_realized_savings": round(total_sav, 2),
        "realized_savings_pct": round((total_sav / total_od * 100.0) if total_od > 0 else 0.0, 2),
        "total_p95_risk_cost": round(float(df_out["p95_spike_cost"].sum()) if not df_out.empty else 0.0, 2),
        "total_cutoff_hours": int(df_out["cutoff_hours"].sum()) if not df_out.empty else 0,
        "total_sla_breach_hours": int(df_out["sla_breach_hours"].sum()) if not df_out.empty else 0,
        "total_saturation_hours": int(df_out["saturation_hours"].sum()) if not df_out.empty else 0,
        "avg_daily_mae": round(float(np.mean(hourly_maes)) if hourly_maes else 0.0, 3),
    }
    return df_out, summary
