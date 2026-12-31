"""
streamlit_app.py

Operational FinOps & MLOps dashboard for the Dynamic Energy & Cloud Cost Optimizer.

Tabs:
  1. Forecast & Schedule: 24h CPU forecast, burst headroom & utilization ceiling,
     On-Demand vs Spot provisioning schedule, cost envelope, and CSV export.
  2. Spot Placement & Risk: Hourly quantile Spot price/spike forecast, economic cutoff
     threshold, and per-(instance_type, availability_zone) candidate comparison.
  3. Model Tracking: Backfilled actuals vs predicted CPU%, hourly residual diagnostics,
     and per-run error breakdown.
  4. MLOps Lifecycle: Active champion, version registry, promotion/rejection audit log,
     KS/PSI & residual drift telemetry, and local MLflow experiment runs.
  5. Data Contract & Governance: Live contract validation, forecast-time leakage firewall,
     and explicit simulation vs live AWS provenance audit.

Run with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import pathlib
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cost_optimizer import (  # noqa: E402
    DEFAULT_MODEL_PATH as _DEFAULT_MODEL_PATH,
    OptimizerConfig,
    build_schedule,
    build_schedule_from_forecast,
    estimate_burst_headroom_pct,
    forecast_cpu,
    forecast_with_champion,
    load_history,
    load_model_spec,
    load_spot_targets,
    price_schedule,
    select_best_spot_target,
    summarize_savings,
)
from src.data.contract import CONTRACT, check_freshness, validate_contract  # noqa: E402
from src.data.provenance import DataProvenance, SourceKind  # noqa: E402
from src.mlops.drift import evaluate_drift  # noqa: E402
from src.mlops.registry import (  # noqa: E402
    DEFAULT_REGISTRY_DIR,
    list_versions as list_registry_versions,
    load_champion_model,
    load_manifest as load_registry_manifest,
)
from src.mlops.tracking import DEFAULT_MLRUNS_DIR, list_tracked_runs  # noqa: E402
from src.models.spot_forecaster import SpotForecastResult, forecast_spot_prices  # noqa: E402
from src.pricing.aws_pricing import (  # noqa: E402
    resolve_on_demand_price,
    supported_instance_types,
    supported_regions,
)

DEFAULT_CSV_PATH = str(PROJECT_ROOT / "data" / "processed" / "cloud_metrics_hourly.csv")
DEFAULT_MODEL_PATH = str(_DEFAULT_MODEL_PATH)
PREDICTIONS_DIR = PROJECT_ROOT / "data" / "predictions"

# Accessible, colorblind-friendly FinOps chart palette
PALETTE = {
    "actual": "#1E293B",      # Slate 800
    "forecast": "#2563EB",    # Blue 600
    "ci_fill": "rgba(37, 99, 235, 0.14)",
    "ceiling": "#DC2626",     # Red 600
    "on_demand": "#2563EB",   # Blue 600
    "spot": "#D97706",        # Amber 600
    "optimized": "#0D9488",   # Teal 600
    "savings_fill": "rgba(13, 148, 136, 0.12)",
    "p95": "#DC2626",         # Red 600
    "muted": "#64748B",       # Slate 500
    "grid": "#E2E8F0",        # Slate 200
}

st.set_page_config(
    page_title="Cloud Cost Optimizer",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        [data-testid="stSidebar"] {
            border-right: 1px solid #E2E8F0;
        }
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        [data-testid="stMetricLabel"] {
            color: #475569;
            font-weight: 600;
            font-size: 0.82rem;
        }
        [data-testid="stMetricValue"] {
            color: #0F172A;
            font-weight: 700;
        }
        [data-testid="stMetricDelta"] {
            color: #0F766E !important;
            font-weight: 600;
        }
        [data-testid="stMetricDelta"] svg {
            fill: #0F766E !important;
        }
        code {
            color: #0F172A !important;
            background-color: #E2E8F0 !important;
            padding: 0.1rem 0.35rem;
            border-radius: 4px;
            font-weight: 600;
        }
        [data-testid="stAlert"] p, [data-testid="stAlert"] strong {
            color: #0F172A !important;
        }
        [data-testid="stCaptionContainer"] p,
        [data-testid="stCaptionContainer"] strong {
            color: #475569 !important;
        }
        [data-testid="stAppViewContainer"] h2 {
            font-size: 1.18rem;
            font-weight: 700;
            color: #0F172A;
            margin-top: 0.75rem;
            margin-bottom: 0.4rem;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.35rem;
            border-bottom: 1px solid #E2E8F0;
            padding-bottom: 0.25rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 6px 6px 0 0;
            padding: 0.5rem 0.9rem;
            font-weight: 600;
            color: #334155;
        }
        .stTabs [aria-selected="true"] {
            color: #1D4ED8;
            background-color: #EFF6FF;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _style_plotly(fig: go.Figure, yaxis_title: str, height: int = 340) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=12, r=12, t=36, b=16),
        yaxis_title=yaxis_title,
        hovermode="x unified",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0F172A", size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(255,255,255,0.8)",
        ),
        xaxis=dict(showgrid=False, linecolor="#CBD5E1"),
        yaxis=dict(gridcolor=PALETTE["grid"], zerolinecolor="#CBD5E1"),
    )
    return fig


_inject_custom_css()


# --------------------------------------------------------------------------- #
# Cached loaders — re-run only when underlying files change
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def _load_history(csv_path: str, mtime: float) -> pd.DataFrame:
    return load_history(csv_path)


@st.cache_data(show_spinner=False)
def _load_model_spec(model_path: str, mtime: float) -> dict:
    return load_model_spec(model_path)


@st.cache_data(show_spinner=False)
def _load_spot_targets(spot_path: str, mtime: float) -> pd.DataFrame:
    return load_spot_targets(spot_path)


@st.cache_data(show_spinner=False)
def _run_pipeline(
    csv_path: str,
    model_path: str,
    csv_mtime: float,
    model_mtime: float,
    spot_path: str | None,
    spot_mtime: float,
    prov_path: str | None,
    prov_mtime: float,
    config_dict: dict,
):
    history = _load_history(csv_path, csv_mtime)
    spec = _load_model_spec(model_path, model_mtime)
    spot_df = _load_spot_targets(spot_path, spot_mtime) if spot_path else None

    cfg_kwargs = dict(config_dict)
    if prov_path and pathlib.Path(prov_path).exists():
        prov = DataProvenance.load(prov_path)
        cfg_kwargs["cpu_source"] = prov.cpu_source
        cfg_kwargs["spot_source"] = prov.spot_source
    else:
        cfg_kwargs["cpu_source"] = SourceKind(cfg_kwargs["cpu_source"])
        cfg_kwargs["spot_source"] = SourceKind(cfg_kwargs["spot_source"])

    if cfg_kwargs.get("on_demand_source"):
        cfg_kwargs["on_demand_source"] = SourceKind(cfg_kwargs["on_demand_source"])

    config = OptimizerConfig(**cfg_kwargs)
    if config.burst_headroom_enabled and config.burst_headroom_pct == 0.0:
        config.burst_headroom_pct = estimate_burst_headroom_pct(history)

    spot_fc_result: SpotForecastResult | None = None
    use_registry_champion = (
        pathlib.Path(model_path).resolve() == _DEFAULT_MODEL_PATH.resolve()
        and (DEFAULT_REGISTRY_DIR / "registry.json").exists()
    )
    if use_registry_champion:
        champ_entry, champ_artifact = load_champion_model(DEFAULT_REGISTRY_DIR)
        point_forecast, conf_int = forecast_with_champion(
            history,
            model_type=champ_entry.model_type,
            artifact=champ_artifact,
            horizon=config.forecast_horizon_hours,
            metrics=champ_entry.metrics,
            allow_persisted_spot=config.allow_persisted_spot_exog,
        )
        selected_itype = None
        selected_az = None
        spot_p95 = None
        spot_risk_adj = None
        if spot_df is not None and not spot_df.empty:
            manual_od = (
                config.on_demand_price_per_hour
                if config.on_demand_source == SourceKind.MANUAL_OVERRIDE
                else None
            )
            try:
                best_t, _ = select_best_spot_target(
                    spot_df,
                    region=config.region,
                    instance_types=[config.instance_type] if config.instance_type else None,
                    risk_weight=config.spot_risk_weight,
                    manual_on_demand_override=manual_od,
                )
                last_spot = best_t.spot_median
                spot_p95 = best_t.spot_p95
                spot_risk_adj = best_t.risk_adjusted_spot_price
                selected_itype = best_t.instance_type
                selected_az = best_t.availability_zone
                config.on_demand_price_per_hour = best_t.on_demand_price
                config.on_demand_source = best_t.on_demand_source
                config.spot_source = best_t.spot_source
                target_hist = spot_df[
                    (spot_df["instance_type"] == best_t.instance_type)
                    & (spot_df["availability_zone"] == best_t.availability_zone)
                ]
                spot_fc_result = forecast_spot_prices(
                    target_hist, horizon=config.forecast_horizon_hours
                )
            except ValueError:
                last_spot = float(history["spot_price_avg"].iloc[-168:].median())
                spot_fc_result = forecast_spot_prices(
                    history, horizon=config.forecast_horizon_hours
                )
        else:
            tail = history.iloc[-min(len(history), 168) :]
            last_spot = float(tail["spot_price_avg"].median())
            if "spot_price_max" in tail.columns:
                spot_p95 = float(tail["spot_price_max"].quantile(0.95))
            spot_fc_result = forecast_spot_prices(
                history, horizon=config.forecast_horizon_hours
            )

        schedule = build_schedule_from_forecast(
            point_forecast,
            conf_int,
            last_spot_price=last_spot,
            config=config,
            spot_p95_price=spot_p95,
            spot_risk_adjusted_price=spot_risk_adj,
            selected_instance_type=selected_itype,
            selected_az=selected_az,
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
        schedule["champion_version"] = champ_entry.version_id
    else:
        point_forecast, conf_int = forecast_cpu(
            history,
            spec,
            config.forecast_horizon_hours,
            allow_persisted_spot=config.allow_persisted_spot_exog,
        )
        schedule = build_schedule(history, spec, config, spot_targets_df=spot_df)
        schedule["champion_version"] = "legacy-file"

    priced = price_schedule(schedule, config)
    summary = summarize_savings(priced)
    summary["burst_headroom_pct"] = config.burst_headroom_pct
    if spot_fc_result is not None:
        summary["spot_cv_mae_model"] = spot_fc_result.cv_mae_model
        summary["spot_cv_mae_baseline"] = spot_fc_result.cv_mae_baseline
        summary["spot_cv_p95_coverage"] = spot_fc_result.cv_p95_coverage

    ranking_df = pd.DataFrame()
    if spot_df is not None and not spot_df.empty:
        try:
            _, ranking_df = select_best_spot_target(
                spot_df,
                region=config.region,
                risk_weight=config.spot_risk_weight,
            )
        except ValueError:
            ranking_df = pd.DataFrame()

    return history, spec, point_forecast, conf_int, priced, summary, ranking_df


def _load_tracking_frames(predictions_dir: pathlib.Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Loads forecast_*.csv files and summarizes per-run backfilled accuracy."""
    if not predictions_dir.exists():
        return pd.DataFrame(), pd.DataFrame()

    frames = []
    run_rows = []
    for fpath in sorted(predictions_dir.glob("forecast_*.csv")):
        df = pd.read_csv(fpath)
        if df.empty:
            continue
        df["source_file"] = fpath.name
        df["target_timestamp"] = pd.to_datetime(df["target_timestamp"], utc=True)
        frames.append(df)

        evaluated = df.dropna(subset=["actual_value", "absolute_error"])
        bias = (
            round(float((evaluated["actual_value"] - evaluated["predicted_value"]).mean()), 3)
            if not evaluated.empty
            else None
        )
        run_rows.append(
            {
                "forecast_file": fpath.name,
                "total_hours": len(df),
                "backfilled_hours": len(evaluated),
                "mae": round(float(evaluated["absolute_error"].mean()), 3) if not evaluated.empty else None,
                "bias": bias,
                "mape_pct": round(float(evaluated["percentage_error"].mean()), 2)
                if not evaluated.empty and evaluated["percentage_error"].notna().any()
                else None,
            }
        )

    all_preds = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    runs_df = pd.DataFrame(run_rows)
    return all_preds, runs_df


# --------------------------------------------------------------------------- #
# Sidebar — Fleet, pricing & risk guardrails
# --------------------------------------------------------------------------- #
st.sidebar.header("FinOps Controls")
st.sidebar.caption("Simulation & guardrail parameters (live AWS disabled).")

st.sidebar.subheader("1. Region & Compute")
regions = supported_regions()
region = st.sidebar.selectbox(
    "AWS Region",
    options=regions,
    index=regions.index("us-east-1"),
    key="region",
)

itypes = supported_instance_types()
instance_type = st.sidebar.selectbox(
    "Instance type",
    options=itypes,
    index=itypes.index("c5.xlarge"),
    key="instance_type",
)

catalog_quote = resolve_on_demand_price(instance_type, region=region)
manual_od_enabled = st.sidebar.checkbox(
    "Override On-Demand price manually",
    value=False,
    key="manual_od_enabled",
)
if manual_od_enabled:
    on_demand_price = st.sidebar.number_input(
        "Manual On-Demand price ($/hour)",
        min_value=0.0,
        value=float(catalog_quote.price_per_hour),
        step=0.01,
        format="%.4f",
        key="manual_od_price",
    )
    od_source = SourceKind.MANUAL_OVERRIDE
else:
    on_demand_price = None
    od_source = catalog_quote.source
    st.sidebar.caption(
        f"Catalog On-Demand rate: **${catalog_quote.price_per_hour:.4f}/hr** "
        f"(`{catalog_quote.source.value}`)"
    )

st.sidebar.subheader("2. Capacity & Target")
current_fleet_size = st.sidebar.number_input(
    "Current fleet size (instances)",
    min_value=1,
    value=4,
    step=1,
    key="current_fleet_size",
)
target_utilization = st.sidebar.slider(
    "Target CPU utilization ceiling (%)",
    min_value=30,
    max_value=95,
    value=70,
    step=5,
    key="target_utilization",
)

with st.sidebar.expander("3. Sizing & Spot Risk Guardrails", expanded=False):
    baseline_mode_label = st.radio(
        "On-Demand floor sizing mode",
        options=[
            "95% CI lower bound (max Spot savings)",
            "Point forecast (expected load guaranteed)",
        ],
        index=0,
        key="baseline_mode_label",
    )
    min_instances = st.number_input("ASG min instances", min_value=1, value=1, step=1, key="min_instances")
    max_instances_val = st.number_input(
        "ASG max instances (0 = uncapped)", min_value=0, value=12, step=1, key="max_instances"
    )
    max_spot_pct = st.slider(
        "Max Spot exposure (% of total fleet)", min_value=0, max_value=100, value=65, step=5, key="max_spot_pct"
    )
    min_spot_discount_pct = st.slider(
        "Min Spot discount cutoff (%)", min_value=0, max_value=40, value=5, step=5, key="min_spot_discount"
    )
    hysteresis_cpu_pct = st.slider(
        "Scaling hysteresis deadband (CPU %)", min_value=0.0, max_value=10.0, value=3.0, step=0.5, key="hysteresis"
    )
    burst_headroom_enabled = st.checkbox("Include intra-hour cpu_max burst headroom", value=True, key="burst")

baseline_mode = "lower" if baseline_mode_label.startswith("95%") else "point"

with st.sidebar.expander("4. Local Data & Model Paths", expanded=False):
    csv_path = st.text_input("Hourly metrics CSV path", value=DEFAULT_CSV_PATH, key="csv_path")
    model_path = st.text_input("Trained model path", value=DEFAULT_MODEL_PATH, key="model_path")


# --------------------------------------------------------------------------- #
# Guard: files must exist
# --------------------------------------------------------------------------- #
missing = [p for p in (csv_path, model_path) if not pathlib.Path(p).exists()]
if missing:
    st.error(
        "Missing required file(s): "
        + ", ".join(missing)
        + "\n\nRun `python src/ingest_aws_data.py --mock` and "
        "`python -m src.pipeline.daily_pipeline` before launching this dashboard."
    )
    st.stop()

try:
    peek_spec = _load_model_spec(model_path, pathlib.Path(model_path).stat().st_mtime)
    allow_legacy_spot = "spot_price_avg" in peek_spec.get("exog_columns", [])
except Exception:
    allow_legacy_spot = False

csv_p = pathlib.Path(csv_path)
spot_p = csv_p.parent / "spot_prices_hourly.csv"
prov_p = csv_p.parent / "ingestion_metadata.json"

config_dict = dict(
    instance_type=instance_type,
    region=region,
    on_demand_price_per_hour=on_demand_price,
    on_demand_source=od_source.value,
    current_fleet_size=int(current_fleet_size),
    target_utilization_pct=float(target_utilization),
    forecast_horizon_hours=24,
    baseline_mode=baseline_mode,
    allow_persisted_spot_exog=allow_legacy_spot,
    min_instances=int(min_instances),
    max_instances=int(max_instances_val) if max_instances_val > 0 else None,
    max_spot_fraction=float(max_spot_pct) / 100.0,
    min_spot_discount_pct=float(min_spot_discount_pct) / 100.0,
    hysteresis_cpu_pct=float(hysteresis_cpu_pct),
    burst_headroom_enabled=bool(burst_headroom_enabled),
    cpu_source=SourceKind.MOCK_SIMULATED.value,
    spot_source=SourceKind.PERSISTED_ESTIMATE.value,
)

try:
    history, spec, point_forecast, conf_int, priced, summary, ranking_df = _run_pipeline(
        csv_path,
        model_path,
        csv_p.stat().st_mtime,
        pathlib.Path(model_path).stat().st_mtime,
        str(spot_p) if spot_p.exists() else None,
        spot_p.stat().st_mtime if spot_p.exists() else 0.0,
        str(prov_p) if prov_p.exists() else None,
        prov_p.stat().st_mtime if prov_p.exists() else 0.0,
        config_dict,
    )
except Exception as e:
    st.error(f"Pipeline failed to run: {e}")
    st.stop()


# --------------------------------------------------------------------------- #
# Header, Freshness & Explicit Provenance Banner
# --------------------------------------------------------------------------- #
freshness = check_freshness(history, max_age_hours=6.0)
champion_tag = str(priced["champion_version"].iloc[0]) if "champion_version" in priced.columns else "v0001"

st.title("Dynamic Energy & Cloud Cost Optimizer")
st.caption(
    f"Data as of {freshness.last_timestamp}  |  "
    f"Target: {summary['selected_instance_type']} ({summary['selected_availability_zone']})  |  "
    f"Champion: `{champion_tag}` ({spec['order']}x{spec['seasonal_order']})  |  "
    f"Spot forecast: `{summary['spot_forecast_method']}`  |  "
    f"Floor: `{baseline_mode}`"
)

if summary["is_simulated"]:
    st.warning(
        "**Simulated / Estimated Pricing Notice** — Not actual AWS billing data. "
        f"CPU source: `{summary['cpu_source']}` | "
        f"Spot source: `{summary['spot_source']}` | "
        f"On-Demand source: `{summary['on_demand_source']}`.",
        icon="⚠️",
    )
else:
    st.success(
        f"Live AWS telemetry & pricing active (`{summary['cpu_source']}`, "
        f"`{summary['spot_source']}`, `{summary['on_demand_source']}`).",
        icon="✅",
    )

if not freshness.is_fresh:
    st.error(
        f"**Stale data warning:** {freshness.message} "
        "Re-run ingestion (`python src/ingest_aws_data.py --mock`) before relying on these forecasts.",
        icon="🚨",
    )

tab_schedule, tab_spot, tab_tracking, tab_lifecycle, tab_governance = st.tabs(
    [
        "Forecast & Schedule",
        "Spot Placement & Risk",
        "Model Tracking",
        "MLOps Lifecycle",
        "Data Contract & Governance",
    ]
)


# --------------------------------------------------------------------------- #
# Tab 1: Forecast & Provisioning Schedule
# --------------------------------------------------------------------------- #
with tab_schedule:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("24h naive (all On-Demand) cost", f"${summary['naive_all_on_demand_cost']:.2f}")
    col2.metric("24h optimized cost", f"${summary['optimized_cost']:.2f}")
    col3.metric(
        "Expected savings",
        f"${summary['total_savings']:.2f}",
        delta=f"{summary['savings_pct']:.1f}%",
    )
    col4.metric(
        "Avg instances/hr",
        f"{summary['avg_on_demand_instances'] + summary['avg_spot_instances']:.1f}",
        delta=f"{summary['spot_exposure_pct']:.0f}% Spot exposure",
    )

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("p95 spike Cost-at-Risk", f"${summary['p95_spike_total_cost']:.2f}")
    r2.metric("100% Spot interruption fallback", f"${summary['interruption_fallback_total_cost']:.2f}")
    r3.metric("Risk-adjusted savings", f"${summary['risk_adjusted_savings']:.2f}")
    r4.metric(
        "Economic cutoff hours",
        f"{summary['economic_cutoff_hours']} / {summary['horizon_hours']}",
        delta=f"Burst headroom +{summary.get('burst_headroom_pct', 0.0):.1f}%",
    )

    st.header("24-Hour CPU Demand Forecast & Sizing Ceiling")
    context = history["cpu_avg"].iloc[-24 * 2 :]
    burst_offset = float(summary.get("burst_headroom_pct", 0.0))

    fig_forecast = go.Figure()
    fig_forecast.add_trace(
        go.Scatter(
            x=context.index,
            y=context.values,
            mode="lines",
            name="Observed CPU (last 48h)",
            line=dict(color=PALETTE["actual"], width=2),
        )
    )
    fig_forecast.add_trace(
        go.Scatter(
            x=conf_int.index,
            y=conf_int["cpu_upper"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig_forecast.add_trace(
        go.Scatter(
            x=conf_int.index,
            y=conf_int["cpu_lower"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor=PALETTE["ci_fill"],
            name="95% Confidence Band",
        )
    )
    fig_forecast.add_trace(
        go.Scatter(
            x=point_forecast.index,
            y=point_forecast.values,
            mode="lines+markers",
            name="Point Forecast",
            line=dict(color=PALETTE["forecast"], width=2.5),
            marker=dict(size=4),
        )
    )
    if burst_offset > 0:
        fig_forecast.add_trace(
            go.Scatter(
                x=point_forecast.index,
                y=(point_forecast + burst_offset).clip(upper=100.0).values,
                mode="lines",
                name=f"Forecast + Burst Headroom (+{burst_offset:.1f}%)",
                line=dict(color=PALETTE["spot"], dash="dot", width=1.8),
            )
        )
    fig_forecast.add_hline(
        y=float(target_utilization),
        line_dash="dash",
        line_color=PALETTE["ceiling"],
        annotation_text=f"Target ceiling ({target_utilization}%)",
        annotation_position="top left",
    )
    fig_forecast.update_yaxes(range=[0, 102])
    st.plotly_chart(_style_plotly(fig_forecast, "CPU Utilization (%)", height=360), use_container_width=True)

    c_left, c_right = st.columns(2)
    with c_left:
        st.header("Hourly Fleet Dispatch (On-Demand vs Spot)")
        fig_schedule = go.Figure()
        fig_schedule.add_trace(
            go.Bar(
                x=priced.index,
                y=priced["on_demand_count"],
                name="On-Demand Floor",
                marker_color=PALETTE["on_demand"],
            )
        )
        fig_schedule.add_trace(
            go.Bar(
                x=priced.index,
                y=priced["spot_count"],
                name="Spot Burst",
                marker_color=PALETTE["spot"],
            )
        )
        fig_schedule.update_layout(barmode="stack")
        fig_schedule.add_hline(
            y=int(min_instances),
            line_dash="dot",
            line_color=PALETTE["muted"],
            annotation_text=f"Min ({min_instances})",
        )
        if max_instances_val > 0:
            fig_schedule.add_hline(
                y=int(max_instances_val),
                line_dash="dash",
                line_color=PALETTE["ceiling"],
                annotation_text=f"Max ({max_instances_val})",
            )
        st.plotly_chart(_style_plotly(fig_schedule, "Instances", height=320), use_container_width=True)

    with c_right:
        st.header("Hourly Cost Envelope & Savings")
        fig_cost = go.Figure()
        fig_cost.add_trace(
            go.Scatter(
                x=priced.index,
                y=priced["naive_all_on_demand_cost"],
                mode="lines",
                name="All On-Demand / Interruption Fallback",
                line=dict(color=PALETTE["on_demand"], width=2),
            )
        )
        fig_cost.add_trace(
            go.Scatter(
                x=priced.index,
                y=priced["optimized_total_cost"],
                mode="lines+markers",
                name="Expected Optimized",
                fill="tonexty",
                fillcolor=PALETTE["savings_fill"],
                line=dict(color=PALETTE["optimized"], width=2.5),
                marker=dict(size=4),
            )
        )
        fig_cost.add_trace(
            go.Scatter(
                x=priced.index,
                y=priced["p95_spike_total_cost"],
                mode="lines",
                name="p95 Spot Spike Risk",
                line=dict(color=PALETTE["p95"], dash="dot", width=1.8),
            )
        )
        st.plotly_chart(_style_plotly(fig_cost, "$ / hour", height=320), use_container_width=True)

    with st.expander("View 24-hour dispatch schedule table & export CSV"):
        display_cols = [
            "cpu_forecast",
            "cpu_lower",
            "cpu_upper",
            "on_demand_count",
            "spot_count",
            "total_instances",
            "instance_type",
            "availability_zone",
            "spot_price_assumed",
            "spot_price_p95",
            "on_demand_price_per_hour",
            "optimized_total_cost",
            "p95_spike_total_cost",
            "naive_all_on_demand_cost",
            "savings",
            "allocation_mode",
            "spot_forecast_method",
        ]
        st.dataframe(priced[display_cols].round(4), use_container_width=True)
        csv_download = priced.to_csv().encode("utf-8")
        st.download_button(
            "Download schedule as CSV",
            data=csv_download,
            file_name="provisioning_schedule.csv",
            mime="text/csv",
        )


# --------------------------------------------------------------------------- #
# Tab 2: Spot Placement & Risk
# --------------------------------------------------------------------------- #
with tab_spot:
    st.header("24-Hour Spot Price Forecast & Economic Cutoff")
    od_rate_val = float(priced["on_demand_price_per_hour"].iloc[0])
    cutoff_price = od_rate_val * (1.0 - float(min_spot_discount_pct) / 100.0)
    spot_cv_model = summary.get("spot_cv_mae_model")
    spot_cv_base = summary.get("spot_cv_mae_baseline")
    spot_cov = summary.get("spot_cv_p95_coverage")

    s1, s2, s3, s4 = st.columns(4)
    s1.metric(
        "Selected Target",
        summary["selected_instance_type"],
        delta=summary["selected_availability_zone"],
    )
    s2.metric(
        "Spot Forecaster",
        "XGB Quantile" if summary["spot_forecast_method"] == "xgboost_quantile" else "Trailing Fallback",
        delta=summary["spot_forecast_method"],
    )
    s3.metric(
        "Spot CV MAE vs Baseline",
        f"${spot_cv_model:.4f}" if spot_cv_model is not None else "N/A",
        delta=f"Base ${spot_cv_base:.4f}" if spot_cv_base is not None else "Short history fallback",
    )
    s4.metric(
        "p95 Empirical Coverage",
        f"{spot_cov * 100:.1f}%" if spot_cov is not None else "N/A",
        delta=f"Cutoff ${cutoff_price:.4f}/hr",
    )

    fig_spot_fc = go.Figure()
    fig_spot_fc.add_trace(
        go.Scatter(
            x=priced.index,
            y=priced["spot_price_p95"],
            mode="lines",
            name="p95 Spike Envelope",
            line=dict(color=PALETTE["p95"], dash="dot", width=1.8),
        )
    )
    fig_spot_fc.add_trace(
        go.Scatter(
            x=priced.index,
            y=priced["spot_price_risk_adjusted"],
            mode="lines+markers",
            name="Risk-Adjusted Spot Rate",
            line=dict(color=PALETTE["spot"], width=2.4),
            marker=dict(size=4),
        )
    )
    fig_spot_fc.add_trace(
        go.Scatter(
            x=priced.index,
            y=priced["spot_price_assumed"],
            mode="lines",
            name="Expected p50 Spot Rate",
            line=dict(color=PALETTE["optimized"], width=2),
        )
    )
    fig_spot_fc.add_hline(
        y=cutoff_price,
        line_dash="dash",
        line_color=PALETTE["ceiling"],
        annotation_text=f"Economic cutoff (${cutoff_price:.4f}/hr)",
        annotation_position="top left",
    )
    st.plotly_chart(_style_plotly(fig_spot_fc, "Spot Price ($ / hr)", height=320), use_container_width=True)

    st.header("Per-Instance-Type & Availability Zone Ranking")
    if ranking_df.empty:
        st.info(
            "No granular `data/processed/spot_prices_hourly.csv` found yet. "
            "Run `python src/ingest_aws_data.py --mock` to generate per-(instance_type, AZ) Spot metrics."
        )
    else:
        labels = ranking_df["instance_type"] + " (" + ranking_df["availability_zone"] + ")"
        fig_rank = go.Figure()
        fig_rank.add_trace(
            go.Bar(
                y=labels,
                x=ranking_df["spot_median"],
                name="Spot Median",
                orientation="h",
                marker_color=PALETTE["optimized"],
            )
        )
        fig_rank.add_trace(
            go.Bar(
                y=labels,
                x=ranking_df["risk_adjusted_spot_price"],
                name="Risk-Adjusted Spot",
                orientation="h",
                marker_color=PALETTE["spot"],
            )
        )
        fig_rank.add_trace(
            go.Bar(
                y=labels,
                x=ranking_df["spot_p95"],
                name="p95 Spike",
                orientation="h",
                marker_color=PALETTE["p95"],
            )
        )
        fig_rank.update_layout(barmode="group")
        _style_plotly(fig_rank, "", height=290)
        fig_rank.update_xaxes(title_text="$ / hour", showgrid=True, gridcolor=PALETTE["grid"])
        fig_rank.update_yaxes(showgrid=False)
        st.plotly_chart(fig_rank, use_container_width=True)
        st.dataframe(ranking_df, use_container_width=True)
        st.caption(
            "Candidates are ranked by risk-adjusted Spot discount vs. regional On-Demand "
            "pricing (`median + risk_weight * (p95 - median)`)."
        )


# --------------------------------------------------------------------------- #
# Tab 3: Forecast Accuracy & Backfill Tracking
# --------------------------------------------------------------------------- #
with tab_tracking:
    all_preds, runs_df = _load_tracking_frames(PREDICTIONS_DIR)
    if all_preds.empty:
        st.info("No prediction logs found in `data/predictions/` yet. Run `python -m src.pipeline.daily_pipeline`.")
    else:
        eval_df = all_preds.dropna(subset=["actual_value", "absolute_error"]).sort_values("target_timestamp")
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Forecast runs logged", len(runs_df))
        t2.metric("Backfilled hours evaluated", len(eval_df))
        if not eval_df.empty:
            residuals = eval_df["actual_value"] - eval_df["predicted_value"]
            t3.metric(
                "Rolling MAE",
                f"{eval_df['absolute_error'].mean():.2f}%",
                delta=f"MAPE {eval_df['percentage_error'].mean():.1f}%",
            )
            t4.metric(
                "Rolling Bias",
                f"{residuals.mean():+.2f}%",
                delta="Actual - Predicted",
            )

            st.header("Backfilled Actuals vs Predicted CPU")
            fig_eval = go.Figure()
            fig_eval.add_trace(
                go.Scatter(
                    x=eval_df["target_timestamp"],
                    y=eval_df["actual_value"],
                    mode="lines+markers",
                    name="Actual CPU (%)",
                    line=dict(color=PALETTE["actual"], width=2),
                    marker=dict(size=4),
                )
            )
            fig_eval.add_trace(
                go.Scatter(
                    x=eval_df["target_timestamp"],
                    y=eval_df["predicted_value"],
                    mode="lines+markers",
                    name="Predicted CPU (%)",
                    line=dict(color=PALETTE["forecast"], dash="dash", width=2),
                    marker=dict(size=4),
                )
            )
            st.plotly_chart(_style_plotly(fig_eval, "CPU avg (%)", height=330), use_container_width=True)

            st.header("Signed Forecast Residuals Over Time")
            bar_colors = [PALETTE["optimized"] if v >= 0 else PALETTE["p95"] for v in residuals]
            fig_res = go.Figure()
            fig_res.add_trace(
                go.Bar(
                    x=eval_df["target_timestamp"],
                    y=residuals,
                    name="Residual (Actual - Pred)",
                    marker_color=bar_colors,
                )
            )
            fig_res.add_hline(y=0.0, line_color=PALETTE["muted"], line_width=1)
            st.plotly_chart(_style_plotly(fig_res, "Error (% pts)", height=260), use_container_width=True)
        else:
            t3.metric("Rolling MAE", "N/A")
            t4.metric("Rolling Bias", "N/A")
            st.info(
                "Prediction files exist, but no target timestamps overlap with observed history yet. "
                "Run `daily_pipeline.py` once new hours arrive to backfill actuals."
            )

        st.header("Logged Forecast Runs")
        st.dataframe(runs_df, use_container_width=True)


# --------------------------------------------------------------------------- #
# Tab 4: MLOps Lifecycle & Experiment Observability
# --------------------------------------------------------------------------- #
with tab_lifecycle:
    st.header("Active Champion & Model Registry")
    reg_manifest_path = DEFAULT_REGISTRY_DIR / "registry.json"
    if not reg_manifest_path.exists():
        st.info(
            "Model registry not initialized yet. Run `python -m src.mlops.lifecycle status` "
            "or `python -m src.pipeline.daily_pipeline` to seed `v0001`."
        )
    else:
        manifest = load_registry_manifest(DEFAULT_REGISTRY_DIR)
        active_vid = manifest.get("active_champion_version", "unknown")
        versions = list_registry_versions(DEFAULT_REGISTRY_DIR)
        active_entry = next((v for v in versions if v.version_id == active_vid), None)
        history_events = manifest.get("history", [])

        retrain_events = [
            e
            for e in history_events
            if e.get("action") in ("promote", "mark_rejected", "retrain_failed", "init_seed")
        ]
        rollback_events = [e for e in history_events if e.get("action") == "rollback"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Active Champion",
            active_vid,
            delta=active_entry.model_type.upper() if active_entry else None,
        )
        m2.metric("Registered Versions", len(versions))
        m3.metric(
            "Last Lifecycle Event",
            retrain_events[-1]["action"] if retrain_events else "none",
        )
        m4.metric(
            "Rollbacks Recorded",
            len(rollback_events),
            delta=rollback_events[-1]["version_id"] if rollback_events else "None",
        )

        if active_entry:
            st.caption(
                f"Champion SHA-256: `{active_entry.artifact_sha256[:16]}...` | "
                f"Registered: `{active_entry.created_at}` | "
                f"MLflow Run: `{active_entry.mlflow_run_id or 'seeded-baseline'}`"
            )

        version_rows = [
            {
                "version_id": v.version_id,
                "model_type": v.model_type,
                "status": v.status,
                "cv_mae": v.metrics.get("cv_mae"),
                "cv_rmse": v.metrics.get("cv_rmse"),
                "test_mae": v.metrics.get("test_mae"),
                "mlflow_run_id": v.mlflow_run_id,
                "created_at": v.created_at,
                "notes": "; ".join(v.metadata.get("rejection_reasons", []))
                if v.status == "rejected"
                else v.metadata.get("trigger_reason", ""),
            }
            for v in versions
        ]
        ver_df = pd.DataFrame(version_rows)
        st.dataframe(ver_df, use_container_width=True)

        if rollback_events:
            st.warning(
                f"Latest rollback: restored `{rollback_events[-1]['version_id']}` "
                f"(demoted `{rollback_events[-1].get('previous_champion')}`) — "
                f"{rollback_events[-1].get('reason', '')}"
            )

        with st.expander("Promotion, Rejection & Rollback Audit Log"):
            st.dataframe(pd.DataFrame(list(reversed(history_events))), use_container_width=True)

    st.header("Statistical & Residual Drift Telemetry (KS / PSI)")
    drift_report = evaluate_drift(history.reset_index(), predictions_dir=PREDICTIONS_DIR)
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Drift Status", drift_report.status.replace("_", " ").title())
    d2.metric(
        "CPU KS Statistic",
        f"{drift_report.cpu_drift.ks_stat:.3f}" if drift_report.cpu_drift else "N/A",
        delta=f"p={drift_report.cpu_drift.ks_pvalue:.4f}" if drift_report.cpu_drift else None,
    )
    d3.metric(
        "CPU PSI",
        f"{drift_report.cpu_drift.psi:.3f}" if drift_report.cpu_drift else "N/A",
        delta=drift_report.cpu_drift.psi_level if drift_report.cpu_drift else None,
    )
    d4.metric(
        "Rolling Residual Bias",
        f"{drift_report.rolling_bias:+.2f}%" if drift_report.rolling_bias is not None else "N/A",
        delta=f"{drift_report.evaluated_rows} hrs evaluated",
    )
    if drift_report.cpu_drift:
        spot_note = (
            f"Spot PSI={drift_report.spot_drift.psi:.3f}, KS={drift_report.spot_drift.ks_stat:.3f}"
            if drift_report.spot_drift
            else "Spot=N/A"
        )
        st.caption(
            f"Recent {drift_report.cpu_drift.recent_count}h vs baseline {drift_report.cpu_drift.reference_count}h "
            f"(PSI <0.10 stable, 0.10–0.25 monitor, >=0.25 drift) | {spot_note}"
        )
    if drift_report.trigger_reasons:
        st.error("Retraining drift triggers active: " + "; ".join(drift_report.trigger_reasons))
    elif drift_report.warnings:
        st.warning("Drift notices: " + "; ".join(drift_report.warnings))

    st.header("Latest Local MLflow Experiment Runs")
    if not DEFAULT_MLRUNS_DIR.exists():
        st.info("No local `mlruns/` found yet. Runs appear automatically after `lifecycle retrain` or drift retraining.")
    else:
        try:
            ml_runs = list_tracked_runs(tracking_dir=DEFAULT_MLRUNS_DIR, max_results=20)
            if not ml_runs:
                st.info("MLflow tracking directory exists, but no runs are logged in the default experiment yet.")
            else:
                ml_rows = [
                    {
                        "run_id": r["run_id"][:12],
                        "run_name": r["run_name"],
                        "model_type": r["params"].get("model_type"),
                        "role": r["tags"].get("role"),
                        "cv_mae": r["metrics"].get("cv_mae"),
                        "test_mae": r["metrics"].get("test_mae"),
                        "naive_cv_mae": r["metrics"].get("naive_cv_mae"),
                        "status": r["status"],
                    }
                    for r in ml_runs
                ]
                ml_df = pd.DataFrame(ml_rows)
                if ml_df["cv_mae"].notna().any():
                    fig_ml = go.Figure()
                    fig_ml.add_trace(
                        go.Bar(
                            x=ml_df["run_name"],
                            y=ml_df["cv_mae"],
                            name="Walk-Forward CV MAE",
                            marker_color=PALETTE["forecast"],
                        )
                    )
                    fig_ml.add_trace(
                        go.Bar(
                            x=ml_df["run_name"],
                            y=ml_df["test_mae"],
                            name="24h Holdout MAE",
                            marker_color=PALETTE["optimized"],
                        )
                    )
                    fig_ml.update_layout(barmode="group")
                    st.plotly_chart(_style_plotly(fig_ml, "MAE (% pts)", height=270), use_container_width=True)
                st.dataframe(ml_df, use_container_width=True)
        except Exception as exc:
            st.warning(f"Could not read local MLflow runs: {exc}")


# --------------------------------------------------------------------------- #
# Tab 5: Data Contract & Governance
# --------------------------------------------------------------------------- #
with tab_governance:
    raw_for_contract = history.reset_index()
    contract_result = validate_contract(raw_for_contract)
    g1, g2, g3, g4 = st.columns(4)
    g1.metric("Contract Status", "PASSED" if contract_result.passed else "FAILED")
    g2.metric("Hourly Observations", len(raw_for_contract))
    g3.metric(
        "Known Exog Features",
        sum(1 for c in CONTRACT.values() if c.availability.value == "known"),
    )
    g4.metric(
        "Leakage-Guarded Columns",
        sum(1 for c in CONTRACT.values() if c.availability.value == "unknown"),
    )

    if contract_result.passed:
        st.success("Data Contract Validation: PASSED (0 errors)")
    else:
        st.error(contract_result.report())

    st.header("Active Data & Pricing Provenance")
    prov_rows = [
        {"component": "CPU Utilization", "source": summary["cpu_source"], "simulated": summary["is_simulated"]},
        {"component": "Spot Pricing", "source": summary["spot_source"], "simulated": summary["is_simulated"]},
        {"component": "On-Demand Pricing", "source": summary["on_demand_source"], "simulated": summary["is_simulated"]},
    ]
    st.dataframe(pd.DataFrame(prov_rows), use_container_width=True)

    contract_rows = [
        {
            "column": spec_item.name,
            "dtype": spec_item.dtype,
            "forecast_availability": spec_item.availability.value.upper(),
            "min": spec_item.min_value,
            "max": spec_item.max_value,
            "notes": spec_item.reason,
        }
        for spec_item in CONTRACT.values()
    ]
    st.header("Column Schema & Leakage Classification")
    st.dataframe(pd.DataFrame(contract_rows), use_container_width=True)


# --------------------------------------------------------------------------- #
# Footer caveats
# --------------------------------------------------------------------------- #
st.divider()
st.caption(
    "**Transparency note:** Simulated/catalog values are explicitly labeled above. "
    "No paid AWS account is required in mock mode; real AWS billing will vary by "
    "workload mix, Spot market liquidity, and regional pricing changes."
)
