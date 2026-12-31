"""
app.py

FastAPI backend serving the Cloud Cost Optimizer REST API and optional built
React static bundle (`frontend/dist/`).

Run locally:
    uvicorn src.api.app:app --reload --port 8000
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import asynccontextmanager
import gc
import logging
import pathlib
import sys
import threading
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import pandas as pd
from pydantic import BaseModel, Field

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cost_optimizer import (  # noqa: E402
    DEFAULT_MODEL_PATH as _DEFAULT_MODEL_PATH,
    OptimizerConfig,
    build_schedule_from_forecast,
    estimate_burst_headroom_pct,
    forecast_with_champion,
    load_history,
    load_spot_targets,
    price_schedule,
    run_rolling_backtest,
    select_best_spot_target,
    select_diversified_spot_targets,
    summarize_savings,
)
from src.data.contract import CONTRACT, check_freshness, validate_contract  # noqa: E402
from src.data.nab_loader import (  # noqa: E402
    NAB_DATASETS,
    NAB_RAW_DIR,
    fetch_nab_csv,
    nab_to_hourly_contract_df,
)
from src.data.provenance import DataProvenance, SourceKind  # noqa: E402
from src.ingest_aws_data import (  # noqa: E402
    aggregate_spot_prices_by_target,
    mock_spot_price_series,
    run_ingestion,
)
from src.mlops.drift import evaluate_drift  # noqa: E402
from src.mlops.registry import (  # noqa: E402
    DEFAULT_REGISTRY_DIR,
    init_registry,
    list_versions as list_registry_versions,
    load_champion_model,
    load_manifest as load_registry_manifest,
    rollback_champion,
)
from src.models.spot_forecaster import SpotForecastResult, forecast_spot_prices  # noqa: E402
from src.pricing.aws_pricing import (  # noqa: E402
    resolve_on_demand_price,
    supported_instance_types,
    supported_regions,
)

log = logging.getLogger("api")

DEFAULT_CSV_PATH = REPO_ROOT / "data" / "processed" / "cloud_metrics_hourly.csv"
DEFAULT_SPOT_PATH = REPO_ROOT / "data" / "processed" / "spot_prices_hourly.csv"
DEFAULT_PROVENANCE_PATH = REPO_ROOT / "data" / "processed" / "ingestion_metadata.json"
DEFAULT_MODEL_PATH = _DEFAULT_MODEL_PATH
PREDICTIONS_DIR = REPO_ROOT / "data" / "predictions"
REGISTRY_DIR = DEFAULT_REGISTRY_DIR
MLRUNS_DIR = REPO_ROOT / "mlruns"
FRONTEND_DIST_DIR = REPO_ROOT / "frontend" / "dist"
NAB_CACHE_DIR = NAB_RAW_DIR


class OptimizeRequest(BaseModel):
    workload: str = "mock"
    region: str = "us-east-1"
    instance_type: str = "c5.xlarge"
    manual_on_demand_price: float | None = Field(default=None, ge=0.0)
    current_fleet_size: int = Field(default=4, ge=1, le=500)
    target_utilization_pct: float = Field(default=70.0, ge=20.0, le=95.0)
    baseline_mode: Literal["lower", "point"] = "lower"
    min_instances: int = Field(default=1, ge=1, le=500)
    max_instances: int | None = Field(default=12, ge=1, le=1000)
    reserved_instances: int = Field(default=0, ge=0, le=500)
    savings_plan_discount_pct: float = Field(default=0.30, ge=0.0, lt=1.0)
    max_spot_fraction: float = Field(default=0.65, ge=0.0, le=1.0)
    min_spot_discount_pct: float = Field(default=0.05, ge=0.0, le=0.9)
    hysteresis_cpu_pct: float = Field(default=3.0, ge=0.0, le=25.0)
    burst_headroom_enabled: bool = True
    spot_risk_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    spot_az_count: int = Field(default=1, ge=1, le=3)


class BacktestRequest(OptimizeRequest):
    window_days: int = Field(default=14, ge=3, le=30)


class RetrainRequest(BaseModel):
    n_folds: int = Field(default=3, ge=1, le=5)
    sarimax_maxiter: int = Field(default=80, ge=15, le=300)
    reason: str = "web_ui_retrain"


class RollbackRequest(BaseModel):
    version_id: str | None = None
    reason: str = "Web UI operator rollback"


class IngestMockRequest(BaseModel):
    lookback_days: int = Field(default=30, ge=7, le=90)


def _clean_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        if pd.isna(val):
            return None
        return float(val)
    except Exception:
        return None


def _ensure_history_and_champion() -> tuple[pd.DataFrame, Any, Any]:
    if not DEFAULT_CSV_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                f"Processed metrics file missing at {DEFAULT_CSV_PATH}. "
                "Click 'Refresh Mock Data' or run `python src/ingest_aws_data.py --mock`."
            ),
        )
    if not DEFAULT_MODEL_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Production model missing at {DEFAULT_MODEL_PATH}.",
        )
    init_registry(registry_dir=REGISTRY_DIR, seed_model_path=DEFAULT_MODEL_PATH)
    champ_entry, champ_artifact = load_champion_model(REGISTRY_DIR)
    history = load_history(DEFAULT_CSV_PATH)
    return history, champ_entry, champ_artifact


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    # Pre-warm the default forecast once on server boot and reclaim transient Kalman buffers
    if DEFAULT_CSV_PATH.exists() and DEFAULT_MODEL_PATH.exists():
        try:
            _prepare_optimization_context(OptimizeRequest())
            gc.collect()
        except Exception as exc:
            log.warning("Startup forecast warm-up skipped: %s", exc)
    yield


app = FastAPI(
    title="Cloud Cost Optimizer API",
    version="1.0.0",
    description="Simulation-safe FinOps forecasting, Spot risk optimization, and MLOps lifecycle API.",
    lifespan=_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def get_health() -> dict[str, Any]:
    history_exists = DEFAULT_CSV_PATH.exists()
    model_exists = DEFAULT_MODEL_PATH.exists()
    champ_vid = "unknown"
    champ_type = "unknown"
    if model_exists:
        try:
            init_registry(registry_dir=REGISTRY_DIR, seed_model_path=DEFAULT_MODEL_PATH)
            champ_entry, _ = load_champion_model(REGISTRY_DIR)
            champ_vid = champ_entry.version_id
            champ_type = champ_entry.model_type
        except Exception as exc:
            log.warning("Health champion lookup warning: %s", exc)

    freshness_info: dict[str, Any] = {
        "is_fresh": False,
        "age_hours": None,
        "last_timestamp": None,
        "message": "Metrics CSV not found yet.",
    }
    if history_exists:
        try:
            hist = load_history(DEFAULT_CSV_PATH)
            fresh = check_freshness(hist.reset_index(), max_age_hours=6.0)
            freshness_info = {
                "is_fresh": bool(fresh.is_fresh),
                "age_hours": round(float(fresh.age_hours), 2),
                "last_timestamp": str(fresh.last_timestamp),
                "message": fresh.message,
            }
        except Exception as exc:
            freshness_info["message"] = str(exc)

    return {
        "status": "ok" if (history_exists and model_exists) else "degraded",
        "simulation_mode": True,
        "active_champion_version": champ_vid,
        "active_model_type": champ_type,
        "freshness": freshness_info,
    }


@app.get("/api/options")
def get_options() -> dict[str, Any]:
    regions = supported_regions()
    itypes = supported_instance_types()
    catalog: dict[str, dict[str, float]] = {}
    for reg in regions:
        reg_rates: dict[str, float] = {}
        for itype in itypes:
            try:
                reg_rates[itype] = round(resolve_on_demand_price(itype, region=reg).price_per_hour, 4)
            except KeyError:
                continue
        catalog[reg] = reg_rates

    workloads: list[dict[str, Any]] = [
        {
            "id": "mock",
            "label": "Deterministic AWS Simulation (30d)",
            "kind": "mock_simulated",
            "description": "Wall-clock synthetic CloudWatch ASG + multi-AZ Spot stream.",
            "cached": DEFAULT_CSV_PATH.exists(),
        }
    ]
    for key, spec in NAB_DATASETS.items():
        workloads.append(
            {
                "id": f"nab:{key}",
                "label": f"NAB Real AWS Trace · {key}",
                "kind": "nab_historical",
                "description": spec.description,
                "cached": (NAB_CACHE_DIR / f"{key}.csv").exists(),
            }
        )

    return {
        "regions": regions,
        "instance_types": itypes,
        "on_demand_catalog": catalog,
        "workloads": workloads,
    }


def _load_workload_data(
    workload: str,
    region: str,
) -> tuple[pd.DataFrame, pd.DataFrame | None, SourceKind, SourceKind, dict[str, Any], bool]:
    if not workload or workload == "mock":
        if not DEFAULT_CSV_PATH.exists():
            raise HTTPException(
                status_code=404,
                detail=(
                    f"Processed metrics file missing at {DEFAULT_CSV_PATH}. "
                    "Click 'Refresh Mock Data' or run `python src/ingest_aws_data.py --mock`."
                ),
            )
        history = load_history(DEFAULT_CSV_PATH)
        fresh = check_freshness(history.reset_index(), max_age_hours=6.0)
        cpu_source = SourceKind.MOCK_SIMULATED
        spot_source = SourceKind.PERSISTED_ESTIMATE
        if DEFAULT_PROVENANCE_PATH.exists():
            prov = DataProvenance.load(DEFAULT_PROVENANCE_PATH)
            cpu_source = prov.cpu_source
            spot_source = prov.spot_source
        spot_df = load_spot_targets(DEFAULT_SPOT_PATH) if DEFAULT_SPOT_PATH.exists() else None
        freshness_dict = {
            "is_fresh": bool(fresh.is_fresh),
            "age_hours": round(float(fresh.age_hours), 2),
            "last_timestamp": str(fresh.last_timestamp),
            "message": fresh.message,
            "replay_mode": False,
        }
        return history, spot_df, cpu_source, spot_source, freshness_dict, False

    if workload.startswith("nab:"):
        dataset_key = workload.split(":", 1)[1]
        if dataset_key not in NAB_DATASETS:
            raise HTTPException(status_code=400, detail=f"Unknown NAB dataset {dataset_key!r}.")
        spec = NAB_DATASETS[dataset_key]
        try:
            raw_df = fetch_nab_csv(dataset_key, cache_dir=NAB_CACHE_DIR)
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Could not load NAB trace {dataset_key!r}: {exc}",
            ) from exc

        hourly_df = nab_to_hourly_contract_df(raw_df)
        if len(hourly_df) > 720:
            hourly_df = hourly_df.iloc[-720:].reset_index(drop=True)
        history = hourly_df.set_index("timestamp").sort_index()
        history.index.freq = "h"

        raw_spot = mock_spot_price_series(
            start=history.index.min().to_pydatetime(),
            end=history.index.max().to_pydatetime(),
            instance_types=["c5.xlarge", "m5.xlarge"],
            azs=[f"{region}a", f"{region}b"],
        )
        spot_df = aggregate_spot_prices_by_target(raw_spot, price_source=SourceKind.MOCK_SIMULATED)
        freshness_dict = {
            "is_fresh": True,
            "age_hours": 0.0,
            "last_timestamp": str(history.index.max()),
            "message": f"Historical NAB replay ({spec.key}): {spec.description}",
            "replay_mode": True,
        }
        return history, spot_df, SourceKind.NAB_HISTORICAL, SourceKind.MOCK_SIMULATED, freshness_dict, True

    raise HTTPException(status_code=400, detail=f"Unsupported workload selector {workload!r}.")


_FORECAST_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_BACKTEST_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_CACHE_LOCK = threading.Lock()
_MAX_FORECAST_CACHE = 4
_MAX_BACKTEST_CACHE = 2


def _file_mtime_ns(path: pathlib.Path) -> int:
    try:
        return path.stat().st_mtime_ns if path.exists() else 0
    except OSError:
        return 0


def _clear_forecast_cache() -> None:
    with _CACHE_LOCK:
        _FORECAST_CACHE.clear()
        _BACKTEST_CACHE.clear()


def _prepare_optimization_context(req: OptimizeRequest) -> dict[str, Any]:
    if req.max_instances is not None and req.max_instances < req.min_instances:
        raise HTTPException(
            status_code=422,
            detail="max_instances must be greater than or equal to min_instances.",
        )
    if not DEFAULT_MODEL_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Production model missing at {DEFAULT_MODEL_PATH}.",
        )
    init_registry(registry_dir=REGISTRY_DIR, seed_model_path=DEFAULT_MODEL_PATH)
    champ_entry, champ_artifact = load_champion_model(REGISTRY_DIR)

    exog_cols = (
        list(champ_artifact.get("exog_columns", []))
        if isinstance(champ_artifact, dict)
        else []
    )
    allow_legacy_spot = "spot_price_avg" in exog_cols

    cache_key = (
        str(DEFAULT_CSV_PATH),
        _file_mtime_ns(DEFAULT_CSV_PATH),
        _file_mtime_ns(DEFAULT_SPOT_PATH),
        str(NAB_CACHE_DIR),
        req.workload,
        req.region,
        req.instance_type,
        champ_entry.version_id,
        round(float(req.spot_risk_weight), 4),
        int(req.spot_az_count),
        req.manual_on_demand_price,
    )
    with _CACHE_LOCK:
        cached = _FORECAST_CACHE.get(cache_key)
        if cached is not None:
            _FORECAST_CACHE.move_to_end(cache_key)
            base = cached
        else:
            history, spot_df, cpu_source, spot_source, freshness_dict, is_replay = _load_workload_data(
                req.workload, req.region
            )
            point_forecast, conf_int = forecast_with_champion(
                history,
                model_type=champ_entry.model_type,
                artifact=champ_artifact,
                horizon=24,
                metrics=champ_entry.metrics,
                allow_persisted_spot=allow_legacy_spot,
            )

            spot_fc_result: SpotForecastResult | None = None
            selected_itype = None
            selected_az = None
            spot_p95 = None
            spot_risk_adj = None
            resolved_od_price = req.manual_on_demand_price
            resolved_od_source = (
                SourceKind.MANUAL_OVERRIDE
                if req.manual_on_demand_price is not None
                else resolve_on_demand_price(req.instance_type, region=req.region).source
            )
            resolved_spot_source = spot_source
            ranking_rows: list[dict[str, Any]] = []
            az_allocations: list[dict[str, Any]] = []

            if spot_df is not None and not spot_df.empty:
                manual_od = req.manual_on_demand_price
                try:
                    if req.spot_az_count > 1:
                        best_t, az_allocations, _ = select_diversified_spot_targets(
                            spot_df,
                            region=req.region,
                            instance_type=req.instance_type,
                            max_azs=req.spot_az_count,
                            risk_weight=req.spot_risk_weight,
                            manual_on_demand_override=manual_od,
                        )
                    else:
                        best_t, _ = select_best_spot_target(
                            spot_df,
                            region=req.region,
                            instance_types=[req.instance_type] if req.instance_type else None,
                            risk_weight=req.spot_risk_weight,
                            manual_on_demand_override=manual_od,
                        )
                        az_allocations = [
                            {
                                "instance_type": best_t.instance_type,
                                "availability_zone": best_t.availability_zone,
                                "weight": 1.0,
                                "share_pct": 100.0,
                                "spot_median": best_t.spot_median,
                                "spot_p95": best_t.spot_p95,
                                "risk_adjusted_spot_price": best_t.risk_adjusted_spot_price,
                            }
                        ]
                    last_spot = best_t.spot_median
                    spot_p95 = best_t.spot_p95
                    spot_risk_adj = best_t.risk_adjusted_spot_price
                    selected_itype = best_t.instance_type
                    selected_az = best_t.availability_zone
                    resolved_od_price = best_t.on_demand_price
                    resolved_od_source = best_t.on_demand_source
                    resolved_spot_source = best_t.spot_source

                    primary_az = az_allocations[0]["availability_zone"]
                    target_hist = spot_df[
                        (spot_df["instance_type"] == best_t.instance_type)
                        & (spot_df["availability_zone"] == primary_az)
                    ]
                    spot_fc_result = forecast_spot_prices(target_hist, horizon=24)
                except ValueError:
                    last_spot = float(history["spot_price_avg"].iloc[-min(len(history), 168) :].median())
                    spot_fc_result = forecast_spot_prices(history, horizon=24)

                try:
                    _, ranking_df = select_best_spot_target(
                        spot_df,
                        region=req.region,
                        risk_weight=req.spot_risk_weight,
                        manual_on_demand_override=manual_od,
                    )
                    ranking_rows = ranking_df.to_dict(orient="records")
                except ValueError:
                    ranking_rows = []
            else:
                tail = history.iloc[-min(len(history), 168) :]
                last_spot = float(tail["spot_price_avg"].median())
                if "spot_price_max" in tail.columns:
                    spot_p95 = float(tail["spot_price_max"].quantile(0.95))
                spot_fc_result = forecast_spot_prices(history, horizon=24)

            if resolved_od_price is None:
                od_q = resolve_on_demand_price(req.instance_type, region=req.region)
                resolved_od_price = od_q.price_per_hour
                resolved_od_source = od_q.source

            tail_hist = history.iloc[-min(len(history), 48) :]
            observed_tail = [
                {
                    "timestamp": ts.isoformat(),
                    "cpu_avg": round(float(row["cpu_avg"]), 2),
                    "cpu_max": round(float(row["cpu_max"]), 2),
                    "spot_price_avg": round(float(row["spot_price_avg"]), 5),
                }
                for ts, row in tail_hist.iterrows()
            ]
            burst_headroom = estimate_burst_headroom_pct(history)

            base = {
                "champ_entry": champ_entry,
                "champ_artifact": champ_artifact,
                "freshness": freshness_dict,
                "is_replay": is_replay,
                "cpu_source": cpu_source,
                "resolved_spot_source": resolved_spot_source,
                "resolved_od_price": resolved_od_price,
                "resolved_od_source": resolved_od_source,
                "allow_legacy_spot": allow_legacy_spot,
                "point_forecast": point_forecast,
                "conf_int": conf_int,
                "last_spot": last_spot,
                "spot_p95": spot_p95,
                "spot_risk_adj": spot_risk_adj,
                "selected_itype": selected_itype,
                "selected_az": selected_az,
                "spot_fc_result": spot_fc_result,
                "ranking_rows": ranking_rows,
                "az_allocations": az_allocations,
                "burst_headroom_pct": burst_headroom,
                "observed_tail": observed_tail,
            }
            _FORECAST_CACHE[cache_key] = base
            if len(_FORECAST_CACHE) > _MAX_FORECAST_CACHE:
                _FORECAST_CACHE.popitem(last=False)
            del history, spot_df
            gc.collect()

    config = OptimizerConfig(
        instance_type=req.instance_type,
        region=req.region,
        on_demand_price_per_hour=base["resolved_od_price"],
        on_demand_source=base["resolved_od_source"],
        current_fleet_size=req.current_fleet_size,
        target_utilization_pct=req.target_utilization_pct,
        forecast_horizon_hours=24,
        baseline_mode=req.baseline_mode,
        allow_persisted_spot_exog=base["allow_legacy_spot"],
        min_instances=req.min_instances,
        max_instances=req.max_instances,
        reserved_instances=req.reserved_instances,
        savings_plan_discount_pct=req.savings_plan_discount_pct,
        max_spot_fraction=req.max_spot_fraction,
        min_spot_discount_pct=req.min_spot_discount_pct,
        hysteresis_cpu_pct=req.hysteresis_cpu_pct,
        burst_headroom_enabled=req.burst_headroom_enabled,
        burst_headroom_pct=base["burst_headroom_pct"] if req.burst_headroom_enabled else 0.0,
        spot_risk_weight=req.spot_risk_weight,
        spot_az_count=req.spot_az_count,
        cpu_source=base["cpu_source"],
        spot_source=base["resolved_spot_source"],
    )

    return {
        **base,
        "config": config,
    }


def _run_strategy(ctx: dict[str, Any], cfg: OptimizerConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    spot_fc_result: SpotForecastResult | None = ctx["spot_fc_result"]
    schedule = build_schedule_from_forecast(
        ctx["point_forecast"],
        ctx["conf_int"],
        last_spot_price=ctx["last_spot"],
        config=cfg,
        spot_p95_price=ctx["spot_p95"],
        spot_risk_adjusted_price=ctx["spot_risk_adj"],
        selected_instance_type=ctx["selected_itype"],
        selected_az=ctx["selected_az"],
        spot_price_forecast=(
            spot_fc_result.p50
            if spot_fc_result and spot_fc_result.method == "xgboost_quantile"
            else None
        ),
        spot_p95_forecast=(
            spot_fc_result.p95
            if spot_fc_result and spot_fc_result.method == "xgboost_quantile"
            else None
        ),
        spot_forecast_method=(
            spot_fc_result.method if spot_fc_result else "trailing_quantile"
        ),
    )
    priced = price_schedule(schedule, cfg)
    summary = summarize_savings(priced)
    return priced, summary


@app.post("/api/optimize")
def post_optimize(req: OptimizeRequest) -> dict[str, Any]:
    ctx = _prepare_optimization_context(req)
    config: OptimizerConfig = ctx["config"]
    champ_entry = ctx["champ_entry"]
    champ_artifact = ctx["champ_artifact"]
    spot_fc_result: SpotForecastResult | None = ctx["spot_fc_result"]

    priced, summary = _run_strategy(ctx, config)
    summary["burst_headroom_pct"] = round(float(config.burst_headroom_pct), 2)
    summary["champion_version"] = champ_entry.version_id
    summary["champion_model_type"] = champ_entry.model_type
    summary["workload"] = req.workload
    summary["replay_mode"] = bool(ctx["is_replay"])
    summary["cutoff_price_threshold"] = round(
        float(config.on_demand_price_per_hour or 0.0) * (1.0 - config.min_spot_discount_pct),
        5,
    )
    if isinstance(champ_artifact, dict) and "order" in champ_artifact:
        summary["model_spec_label"] = (
            f"SARIMAX{tuple(champ_artifact['order'])}x{tuple(champ_artifact['seasonal_order'])}"
        )
    else:
        summary["model_spec_label"] = f"{champ_entry.model_type.upper()} ({champ_entry.version_id})"
    if spot_fc_result is not None:
        summary["spot_cv_mae_model"] = spot_fc_result.cv_mae_model
        summary["spot_cv_mae_baseline"] = spot_fc_result.cv_mae_baseline
        summary["spot_cv_p95_coverage"] = spot_fc_result.cv_p95_coverage

    observed_tail = ctx["observed_tail"]

    schedule_rows = []
    for ts, row in priced.iterrows():
        schedule_rows.append(
            {
                "timestamp": ts.isoformat(),
                "cpu_forecast": round(float(row["cpu_forecast"]), 2),
                "cpu_lower": round(float(row["cpu_lower"]), 2),
                "cpu_upper": round(float(row["cpu_upper"]), 2),
                "cpu_with_burst": round(
                    min(100.0, float(row["cpu_forecast"]) + float(config.burst_headroom_pct)),
                    2,
                ),
                "on_demand_count": int(row["on_demand_count"]),
                "reserved_covered_count": int(row["reserved_covered_count"]),
                "on_demand_flex_count": int(row["on_demand_flex_count"]),
                "spot_count": int(row["spot_count"]),
                "total_instances": int(row["total_instances"]),
                "instance_type": str(row["instance_type"]),
                "availability_zone": str(row["availability_zone"]),
                "spot_price_assumed": round(float(row["spot_price_assumed"]), 5),
                "spot_price_p95": round(float(row["spot_price_p95"]), 5),
                "spot_price_risk_adjusted": round(float(row["spot_price_risk_adjusted"]), 5),
                "on_demand_price_per_hour": round(float(row["on_demand_price_per_hour"]), 4),
                "reserved_cost": round(float(row["reserved_cost"]), 4),
                "on_demand_cost": round(float(row["on_demand_cost"]), 4),
                "spot_cost": round(float(row["spot_cost"]), 4),
                "optimized_total_cost": round(float(row["optimized_total_cost"]), 4),
                "p95_spike_total_cost": round(float(row["p95_spike_total_cost"]), 4),
                "naive_all_on_demand_cost": round(float(row["naive_all_on_demand_cost"]), 4),
                "savings": round(float(row["savings"]), 4),
                "allocation_mode": str(row["allocation_mode"]),
                "spot_forecast_method": str(row["spot_forecast_method"]),
            }
        )

    return {
        "summary": summary,
        "freshness": ctx["freshness"],
        "observed_tail": observed_tail,
        "schedule": schedule_rows,
        "spot_ranking": ctx["ranking_rows"],
        "spot_az_allocations": ctx["az_allocations"],
    }


@app.post("/api/backtest")
def post_backtest(req: BacktestRequest) -> dict[str, Any]:
    """Runs an out-of-sample rolling historical daily backtest over mock or NAB telemetry."""
    ctx = _prepare_optimization_context(req)
    bt_key = (
        str(DEFAULT_CSV_PATH),
        _file_mtime_ns(DEFAULT_CSV_PATH),
        ctx["champ_entry"].version_id,
        req.model_dump_json(),
    )
    with _CACHE_LOCK:
        cached_bt = _BACKTEST_CACHE.get(bt_key)
        if cached_bt is not None:
            _BACKTEST_CACHE.move_to_end(bt_key)
            return cached_bt
        history, spot_df, _, _, _, _ = _load_workload_data(req.workload, req.region)
        daily_df, bt_summary = run_rolling_backtest(
            history,
            model_type=ctx["champ_entry"].model_type,
            artifact=ctx["champ_artifact"],
            config=ctx["config"],
            spot_targets_df=spot_df,
            metrics=ctx["champ_entry"].metrics,
            window_days=req.window_days,
        )
        del history, spot_df
        res = {
            "workload": req.workload,
            "instance_type": ctx["selected_itype"] or ctx["config"].instance_type,
            "availability_zone": ctx["selected_az"] or ctx["config"].region,
            "window_days": req.window_days,
            "summary": bt_summary,
            "days": daily_df.to_dict(orient="records"),
        }
        _BACKTEST_CACHE[bt_key] = res
        if len(_BACKTEST_CACHE) > _MAX_BACKTEST_CACHE:
            _BACKTEST_CACHE.popitem(last=False)
        gc.collect()
        return res


def _clone_optimizer_config(
    base_cfg: OptimizerConfig,
    *,
    target_util: float,
    baseline_mode: Literal["lower", "point"],
    max_spot_fraction: float,
    min_spot_discount_pct: float,
    hysteresis_cpu_pct: float,
) -> OptimizerConfig:
    burst_pct = (
        float(base_cfg.burst_headroom_pct)
        if base_cfg.burst_headroom_enabled
        else 0.0
    )
    return OptimizerConfig(
        instance_type=base_cfg.instance_type,
        region=base_cfg.region,
        on_demand_price_per_hour=base_cfg.on_demand_price_per_hour,
        on_demand_source=base_cfg.on_demand_source,
        current_fleet_size=base_cfg.current_fleet_size,
        target_utilization_pct=target_util,
        forecast_horizon_hours=base_cfg.forecast_horizon_hours,
        baseline_mode=baseline_mode,
        allow_persisted_spot_exog=base_cfg.allow_persisted_spot_exog,
        min_instances=base_cfg.min_instances,
        max_instances=base_cfg.max_instances,
        reserved_instances=base_cfg.reserved_instances,
        savings_plan_discount_pct=base_cfg.savings_plan_discount_pct,
        burst_headroom_enabled=base_cfg.burst_headroom_enabled,
        burst_headroom_pct=burst_pct,
        hysteresis_cpu_pct=hysteresis_cpu_pct,
        max_spot_fraction=max_spot_fraction,
        min_spot_discount_pct=min_spot_discount_pct,
        spot_risk_weight=base_cfg.spot_risk_weight,
        spot_az_count=base_cfg.spot_az_count,
        cpu_source=base_cfg.cpu_source,
        spot_source=base_cfg.spot_source,
    )


@app.post("/api/compare-strategies")
def post_compare_strategies(req: OptimizeRequest) -> dict[str, Any]:
    """Evaluates Custom vs Balanced vs Max Savings vs High Reliability on one shared forecast."""
    ctx = _prepare_optimization_context(req)
    base_cfg: OptimizerConfig = ctx["config"]

    presets: list[tuple[str, str, OptimizerConfig]] = [
        ("Current Custom", "Active simulator slider configuration", base_cfg),
        (
            "Balanced FinOps",
            "70% ceiling · Lower CI floor · 65% max Spot",
            _clone_optimizer_config(
                base_cfg,
                target_util=70.0,
                baseline_mode="lower",
                max_spot_fraction=0.65,
                min_spot_discount_pct=0.05,
                hysteresis_cpu_pct=3.0,
            ),
        ),
        (
            "Max Savings",
            "75% ceiling · Lower CI floor · 80% max Spot",
            _clone_optimizer_config(
                base_cfg,
                target_util=75.0,
                baseline_mode="lower",
                max_spot_fraction=0.80,
                min_spot_discount_pct=0.05,
                hysteresis_cpu_pct=2.0,
            ),
        ),
        (
            "High Reliability",
            "60% ceiling · Point floor · 35% max Spot",
            _clone_optimizer_config(
                base_cfg,
                target_util=60.0,
                baseline_mode="point",
                max_spot_fraction=0.35,
                min_spot_discount_pct=0.15,
                hysteresis_cpu_pct=4.0,
            ),
        ),
    ]

    rows = []
    for name, desc, cfg in presets:
        _, smry = _run_strategy(ctx, cfg)
        rows.append(
            {
                "name": name,
                "description": desc,
                "baseline_mode": cfg.baseline_mode,
                "target_utilization_pct": cfg.target_utilization_pct,
                "max_spot_pct": round(cfg.max_spot_fraction * 100),
                "naive_cost": smry["naive_all_on_demand_cost"],
                "optimized_cost": smry["optimized_cost"],
                "total_savings": smry["total_savings"],
                "savings_pct": smry["savings_pct"],
                "p95_spike_total_cost": smry["p95_spike_total_cost"],
                "risk_adjusted_savings": smry["risk_adjusted_savings"],
                "spot_exposure_pct": smry["spot_exposure_pct"],
                "avg_on_demand_instances": smry["avg_on_demand_instances"],
                "avg_spot_instances": smry["avg_spot_instances"],
                "economic_cutoff_hours": smry["economic_cutoff_hours"],
            }
        )

    return {
        "workload": req.workload,
        "selected_instance_type": ctx["selected_itype"] or base_cfg.instance_type,
        "selected_availability_zone": ctx["selected_az"] or base_cfg.region,
        "strategies": rows,
    }


@app.post("/api/optimize-surface")
def post_optimize_surface(req: OptimizeRequest) -> dict[str, Any]:
    """Sweeps a 7x7 guardrail surface (max_spot_fraction x target_utilization_pct) on the cached forecast."""
    ctx = _prepare_optimization_context(req)
    base_cfg: OptimizerConfig = ctx["config"]
    spot_fractions = [0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0]
    target_utils = [50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 85.0]

    points: list[dict[str, Any]] = []
    for util in target_utils:
        for frac in spot_fractions:
            cfg = _clone_optimizer_config(
                base_cfg,
                target_util=util,
                baseline_mode=base_cfg.baseline_mode,
                max_spot_fraction=frac,
                min_spot_discount_pct=base_cfg.min_spot_discount_pct,
                hysteresis_cpu_pct=base_cfg.hysteresis_cpu_pct,
            )
            _, smry = _run_strategy(ctx, cfg)
            avg_inst = round(
                float(smry["avg_on_demand_instances"]) + float(smry["avg_spot_instances"]),
                2,
            )
            points.append(
                {
                    "max_spot_fraction": frac,
                    "spot_cap_pct": int(round(frac * 100)),
                    "target_utilization_pct": float(util),
                    "optimized_cost": float(smry["optimized_cost"]),
                    "total_savings": float(smry["total_savings"]),
                    "savings_pct": float(smry["savings_pct"]),
                    "risk_adjusted_savings": float(smry["risk_adjusted_savings"]),
                    "p95_spike_total_cost": float(smry["p95_spike_total_cost"]),
                    "spot_exposure_pct": float(smry["spot_exposure_pct"]),
                    "avg_instances": avg_inst,
                    "economic_cutoff_hours": int(smry["economic_cutoff_hours"]),
                    "is_pareto": False,
                }
            )

    # Mark Pareto-optimal frontier points: maximize risk-adjusted savings while keeping p95 spend & CPU ceiling low
    for i, p in enumerate(points):
        dominated = any(
            j != i
            and q["risk_adjusted_savings"] >= p["risk_adjusted_savings"]
            and q["p95_spike_total_cost"] <= p["p95_spike_total_cost"]
            and q["target_utilization_pct"] <= p["target_utilization_pct"]
            and (
                q["risk_adjusted_savings"] > p["risk_adjusted_savings"]
                or q["p95_spike_total_cost"] < p["p95_spike_total_cost"]
                or q["target_utilization_pct"] < p["target_utilization_pct"]
            )
            for j, q in enumerate(points)
        )
        p["is_pareto"] = not dominated

    safe_candidates = [p for p in points if p["target_utilization_pct"] <= 75.0]
    pool = safe_candidates if safe_candidates else points
    recommended = max(
        pool,
        key=lambda p: (p["risk_adjusted_savings"], -p["p95_spike_total_cost"], -p["target_utilization_pct"]),
    )

    return {
        "workload": req.workload,
        "selected_instance_type": ctx["selected_itype"] or base_cfg.instance_type,
        "selected_availability_zone": ctx["selected_az"] or base_cfg.region,
        "spot_fractions_pct": [int(round(f * 100)) for f in spot_fractions],
        "target_utils_pct": [int(u) for u in target_utils],
        "recommended_point": recommended,
        "points": points,
    }


@app.get("/api/tracking")
def get_tracking() -> dict[str, Any]:
    if not PREDICTIONS_DIR.exists():
        return {"runs": [], "points": [], "summary": {"total_runs": 0, "evaluated_hours": 0, "rolling_mae": None, "rolling_bias": None, "rolling_mape": None}}

    frames: list[pd.DataFrame] = []
    run_rows: list[dict[str, Any]] = []
    for fpath in sorted(PREDICTIONS_DIR.glob("forecast_*.csv")):
        try:
            df = pd.read_csv(fpath)
        except Exception:
            continue
        if df.empty or "target_timestamp" not in df.columns:
            continue
        df["source_file"] = fpath.name
        df["target_timestamp"] = pd.to_datetime(df["target_timestamp"], utc=True)
        frames.append(df)

        if {"actual_value", "absolute_error"}.issubset(df.columns):
            evaluated = df.dropna(subset=["actual_value", "absolute_error"])
        else:
            evaluated = pd.DataFrame()
        bias = (
            round(float((evaluated["actual_value"] - evaluated["predicted_value"]).mean()), 3)
            if not evaluated.empty
            else None
        )
        run_rows.append(
            {
                "forecast_file": fpath.name,
                "total_hours": int(len(df)),
                "backfilled_hours": int(len(evaluated)),
                "mae": round(float(evaluated["absolute_error"].mean()), 3) if not evaluated.empty else None,
                "bias": bias,
                "mape_pct": (
                    round(float(evaluated["percentage_error"].mean()), 2)
                    if not evaluated.empty and "percentage_error" in evaluated.columns and evaluated["percentage_error"].notna().any()
                    else None
                ),
            }
        )

    if not frames:
        return {"runs": run_rows, "points": [], "summary": {"total_runs": len(run_rows), "evaluated_hours": 0, "rolling_mae": None, "rolling_bias": None, "rolling_mape": None}}

    all_preds = pd.concat(frames, ignore_index=True)
    if {"actual_value", "absolute_error"}.issubset(all_preds.columns):
        eval_df = all_preds.dropna(subset=["actual_value", "absolute_error"]).sort_values("target_timestamp")
    else:
        eval_df = pd.DataFrame()

    points = []
    if not eval_df.empty:
        for _, row in eval_df.iterrows():
            actual_v = float(row["actual_value"])
            pred_v = float(row["predicted_value"])
            points.append(
                {
                    "timestamp": pd.to_datetime(row["target_timestamp"], utc=True).isoformat(),
                    "actual": round(actual_v, 2),
                    "predicted": round(pred_v, 2),
                    "residual": round(actual_v - pred_v, 2),
                    "abs_error": round(float(row["absolute_error"]), 2),
                    "source_file": str(row["source_file"]),
                }
            )
        residuals = eval_df["actual_value"].astype(float) - eval_df["predicted_value"].astype(float)
        rolling_mae = round(float(eval_df["absolute_error"].mean()), 3)
        rolling_bias = round(float(residuals.mean()), 3)
        rolling_mape = (
            round(float(eval_df["percentage_error"].mean()), 2)
            if "percentage_error" in eval_df.columns and eval_df["percentage_error"].notna().any()
            else None
        )
    else:
        rolling_mae = None
        rolling_bias = None
        rolling_mape = None

    return {
        "runs": run_rows,
        "points": points,
        "summary": {
            "total_runs": len(run_rows),
            "evaluated_hours": len(points),
            "rolling_mae": rolling_mae,
            "rolling_bias": rolling_bias,
            "rolling_mape": rolling_mape,
        },
    }


@app.get("/api/mlops")
def get_mlops() -> dict[str, Any]:
    if not DEFAULT_MODEL_PATH.exists():
        raise HTTPException(status_code=404, detail=f"Production model missing at {DEFAULT_MODEL_PATH}")

    init_registry(registry_dir=REGISTRY_DIR, seed_model_path=DEFAULT_MODEL_PATH)
    manifest = load_registry_manifest(REGISTRY_DIR)
    active_vid = manifest.get("active_champion_version", "unknown")
    versions = list_registry_versions(REGISTRY_DIR)
    history_events = list(reversed(manifest.get("history", [])))

    version_rows = [
        {
            "version_id": v.version_id,
            "model_type": v.model_type,
            "status": v.status,
            "artifact_sha256": v.artifact_sha256,
            "created_at": v.created_at,
            "mlflow_run_id": v.mlflow_run_id,
            "cv_mae": _clean_float(v.metrics.get("cv_mae")),
            "cv_rmse": _clean_float(v.metrics.get("cv_rmse")),
            "test_mae": _clean_float(v.metrics.get("test_mae")),
            "test_rmse": _clean_float(v.metrics.get("test_rmse")),
            "notes": (
                "; ".join(v.metadata.get("rejection_reasons", []))
                if v.status == "rejected"
                else str(v.metadata.get("trigger_reason", ""))
            ),
        }
        for v in versions
    ]

    drift_dict = None
    if DEFAULT_CSV_PATH.exists():
        hist_df = load_history(DEFAULT_CSV_PATH).reset_index()
        drift_dict = evaluate_drift(hist_df, predictions_dir=PREDICTIONS_DIR).to_dict()

    ml_runs: list[dict[str, Any]] = []
    if MLRUNS_DIR.exists():
        try:
            from src.mlops.tracking import list_tracked_runs

            for r in list_tracked_runs(tracking_dir=MLRUNS_DIR, max_results=20):
                ml_runs.append(
                    {
                        "run_id": r["run_id"],
                        "run_name": r["run_name"],
                        "model_type": r["params"].get("model_type"),
                        "role": r["tags"].get("role"),
                        "cv_mae": _clean_float(r["metrics"].get("cv_mae")),
                        "test_mae": _clean_float(r["metrics"].get("test_mae")),
                        "naive_cv_mae": _clean_float(r["metrics"].get("naive_cv_mae")),
                        "status": r["status"],
                    }
                )
        except Exception as exc:
            log.warning("Could not list MLflow runs: %s", exc)

    return {
        "active_champion_version": active_vid,
        "versions": version_rows,
        "history": history_events,
        "drift": drift_dict,
        "mlflow_runs": ml_runs,
    }


@app.post("/api/mlops/retrain")
def post_mlops_retrain(req: RetrainRequest) -> dict[str, Any]:
    from src.mlops.lifecycle import PromotionGateConfig, retrain_and_evaluate

    history, _, _ = _ensure_history_and_champion()
    raw_df = history.reset_index()
    cfg = PromotionGateConfig(n_folds=req.n_folds, sarimax_maxiter=req.sarimax_maxiter)
    report = retrain_and_evaluate(
        raw_df,
        gate_cfg=cfg,
        registry_dir=REGISTRY_DIR,
        tracking_dir=MLRUNS_DIR,
        seed_model_path=DEFAULT_MODEL_PATH,
        trigger_reason=req.reason,
    )
    _clear_forecast_cache()
    return {
        "status": report.status,
        "champion_before": report.champion_before,
        "champion_after": report.champion_after,
        "promoted_version": report.promoted_version,
        "error": report.error,
        "evaluations": [
            {
                "model_type": ev.model_type,
                "cv_mae": ev.cv_mae,
                "cv_rmse": ev.cv_rmse,
                "test_mae": ev.test_mae,
                "naive_cv_mae": ev.naive_cv_mae,
                "converged": ev.converged,
                "passed_gates": ev.passed_gates,
                "rejection_reasons": ev.rejection_reasons,
                "version_id": ev.registered_version.version_id if ev.registered_version else None,
            }
            for ev in report.evaluations
        ],
    }


@app.post("/api/mlops/rollback")
def post_mlops_rollback(req: RollbackRequest) -> dict[str, Any]:
    init_registry(registry_dir=REGISTRY_DIR, seed_model_path=DEFAULT_MODEL_PATH)
    try:
        restored = rollback_champion(
            target_version=req.version_id,
            reason=req.reason,
            registry_dir=REGISTRY_DIR,
        )
        _clear_forecast_cache()
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "restored_version": restored.version_id,
        "model_type": restored.model_type,
        "status": restored.status,
    }


@app.get("/api/governance")
def get_governance() -> dict[str, Any]:
    history, _, _ = _ensure_history_and_champion()
    raw_df = history.reset_index()
    contract_result = validate_contract(raw_df)

    cpu_src = SourceKind.MOCK_SIMULATED.value
    spot_src = SourceKind.MOCK_SIMULATED.value
    if DEFAULT_PROVENANCE_PATH.exists():
        prov = DataProvenance.load(DEFAULT_PROVENANCE_PATH)
        cpu_src = prov.cpu_source.value
        spot_src = prov.spot_source.value

    schema_rows = [
        {
            "column": item.name,
            "dtype": item.dtype,
            "forecast_availability": item.availability.value.upper(),
            "min": item.min_value,
            "max": item.max_value,
            "notes": item.reason,
        }
        for item in CONTRACT.values()
    ]

    return {
        "passed": bool(contract_result.passed),
        "errors": list(contract_result.errors),
        "observations": int(len(raw_df)),
        "known_columns": sum(1 for item in CONTRACT.values() if item.availability.value == "known"),
        "guarded_columns": sum(1 for item in CONTRACT.values() if item.availability.value == "unknown"),
        "provenance": [
            {"component": "CPU Utilization", "source": cpu_src, "simulated": True},
            {"component": "Spot Pricing", "source": spot_src, "simulated": True},
            {
                "component": "On-Demand Catalog",
                "source": SourceKind.STATIC_CATALOG_ESTIMATE.value,
                "simulated": True,
            },
        ],
        "schema": schema_rows,
    }


@app.post("/api/ingest/mock")
def post_ingest_mock(req: IngestMockRequest) -> dict[str, Any]:
    run_ingestion(
        asg_name="my-production-asg",
        instance_types=["c5.xlarge", "m5.xlarge"],
        availability_zones=["us-east-1a", "us-east-1b"],
        lookback_days=req.lookback_days,
        mock=True,
        output_path=DEFAULT_CSV_PATH,
    )
    _clear_forecast_cache()
    hist = load_history(DEFAULT_CSV_PATH)
    fresh = check_freshness(hist.reset_index(), max_age_hours=6.0)
    return {
        "rows": int(len(hist)),
        "last_timestamp": str(fresh.last_timestamp),
        "is_fresh": bool(fresh.is_fresh),
        "age_hours": round(float(fresh.age_hours), 2),
    }


# Serve built React SPA when `frontend/dist` exists (production / Docker mode)
if FRONTEND_DIST_DIR.exists() and (FRONTEND_DIST_DIR / "index.html").exists():
    assets_dir = FRONTEND_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        candidate = FRONTEND_DIST_DIR / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST_DIR / "index.html")
