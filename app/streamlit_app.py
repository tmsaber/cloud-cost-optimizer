"""
streamlit_app.py

Interactive operational dashboard for the Dynamic Energy & Cloud Cost Optimizer.

Tabs:
  1. Forecast & Schedule: 24h SARIMAX CPU forecast, risk-aware On-Demand vs Spot
     provisioning schedule, p95 Cost-at-Risk, and interruption fallback cost.
  2. Spot Placement & Risk: Per-(instance_type, availability_zone) Spot price
     ranking, spike rate, and risk-adjusted discount vs On-Demand.
  3. Model Tracking: Backfilled actuals vs predicted CPU% and rolling MAE/MAPE.
  4. Data Contract & Governance: Live contract validation and provenance status.

Run with:
    streamlit run app/streamlit_app.py
"""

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
    forecast_cpu,
    load_history,
    load_model_spec,
    load_spot_targets,
    price_schedule,
    select_best_spot_target,
    summarize_savings,
)
from src.data.contract import CONTRACT, check_freshness, validate_contract  # noqa: E402
from src.data.provenance import DataProvenance, SourceKind  # noqa: E402
from src.pricing.aws_pricing import (  # noqa: E402
    resolve_on_demand_price,
    supported_instance_types,
    supported_regions,
)

DEFAULT_CSV_PATH = str(PROJECT_ROOT / "data" / "processed" / "cloud_metrics_hourly.csv")
DEFAULT_MODEL_PATH = str(_DEFAULT_MODEL_PATH)
PREDICTIONS_DIR = PROJECT_ROOT / "data" / "predictions"

st.set_page_config(page_title="Cloud Cost Optimizer", layout="wide")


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
    point_forecast, conf_int = forecast_cpu(
        history,
        spec,
        config.forecast_horizon_hours,
        allow_persisted_spot=config.allow_persisted_spot_exog,
    )
    schedule = build_schedule(history, spec, config, spot_targets_df=spot_df)
    priced = price_schedule(schedule, config)
    summary = summarize_savings(priced)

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
        run_rows.append(
            {
                "forecast_file": fpath.name,
                "total_hours": len(df),
                "backfilled_hours": len(evaluated),
                "mae": round(float(evaluated["absolute_error"].mean()), 3) if not evaluated.empty else None,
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
st.sidebar.header("Fleet & Pricing Configuration")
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

with st.sidebar.expander("Sizing & Spot Risk Guardrails", expanded=False):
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

st.sidebar.divider()
csv_path = st.sidebar.text_input("Hourly metrics CSV path", value=DEFAULT_CSV_PATH, key="csv_path")
model_path = st.sidebar.text_input("Trained model path", value=DEFAULT_MODEL_PATH, key="model_path")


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

st.title("Dynamic Energy & Cloud Cost Optimizer")
st.caption(
    f"Data as of {freshness.last_timestamp}  |  "
    f"Target: {summary['selected_instance_type']} ({summary['selected_availability_zone']})  |  "
    f"Model: SARIMAX{spec['order']}x{spec['seasonal_order']}  |  "
    f"Exogenous: {', '.join(spec['exog_columns'])}  |  "
    f"Floor mode: `{baseline_mode}`"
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

tab_schedule, tab_spot, tab_tracking, tab_governance = st.tabs(
    ["Forecast & Schedule", "Spot Placement & Risk", "Model Tracking", "Data Contract & Governance"]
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
    r4.metric("Economic cutoff hours", f"{summary['economic_cutoff_hours']} / {summary['horizon_hours']}")

    st.subheader("24-Hour CPU Forecast")
    context = history["cpu_avg"].iloc[-24 * 2 :]

    fig_forecast = go.Figure()
    fig_forecast.add_trace(
        go.Scatter(
            x=context.index,
            y=context.values,
            mode="lines",
            name="Actual (last 48h)",
            line=dict(color="steelblue"),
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
            fillcolor="rgba(220,20,60,0.15)",
            name="95% CI",
        )
    )
    fig_forecast.add_trace(
        go.Scatter(
            x=point_forecast.index,
            y=point_forecast.values,
            mode="lines",
            name="Forecast",
            line=dict(color="firebrick", dash="dash"),
        )
    )
    fig_forecast.update_layout(
        height=360,
        margin=dict(l=10, r=10, t=30, b=10),
        yaxis_title="CPU avg (%)",
        legend=dict(orientation="h", y=1.1),
    )
    st.plotly_chart(fig_forecast, use_container_width=True)

    st.subheader("Provisioning Schedule: On-Demand vs Spot")
    fig_schedule = go.Figure()
    fig_schedule.add_trace(
        go.Bar(x=priced.index, y=priced["on_demand_count"], name="On-Demand", marker_color="steelblue")
    )
    fig_schedule.add_trace(
        go.Bar(x=priced.index, y=priced["spot_count"], name="Spot", marker_color="darkorange")
    )
    fig_schedule.update_layout(
        barmode="stack",
        height=320,
        margin=dict(l=10, r=10, t=30, b=10),
        yaxis_title="Instance count",
        legend=dict(orientation="h", y=1.1),
    )
    st.plotly_chart(fig_schedule, use_container_width=True)

    st.subheader("Hourly Cost: Optimized vs p95 Spike vs All-On-Demand")
    fig_cost = go.Figure()
    fig_cost.add_trace(
        go.Scatter(
            x=priced.index,
            y=priced["naive_all_on_demand_cost"],
            mode="lines+markers",
            name="All On-Demand / Interruption Fallback",
            line=dict(color="steelblue"),
        )
    )
    fig_cost.add_trace(
        go.Scatter(
            x=priced.index,
            y=priced["p95_spike_total_cost"],
            mode="lines",
            name="p95 Spot Spike Scenario",
            line=dict(color="crimson", dash="dot"),
        )
    )
    fig_cost.add_trace(
        go.Scatter(
            x=priced.index,
            y=priced["optimized_total_cost"],
            mode="lines+markers",
            name="Optimized (Expected)",
            line=dict(color="darkorange"),
        )
    )
    fig_cost.update_layout(
        height=340,
        margin=dict(l=10, r=10, t=30, b=10),
        yaxis_title="$ / hour",
        legend=dict(orientation="h", y=1.1),
    )
    st.plotly_chart(fig_cost, use_container_width=True)

    with st.expander("View full 24-hour schedule table"):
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
    st.subheader("Per-Instance-Type & Availability Zone Spot Ranking")
    if ranking_df.empty:
        st.info(
            "No granular `data/processed/spot_prices_hourly.csv` found yet. "
            "Run `python src/ingest_aws_data.py --mock` to generate per-(instance_type, AZ) Spot metrics."
        )
    else:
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
        t1, t2, t3 = st.columns(3)
        t1.metric("Forecast runs logged", len(runs_df))
        t2.metric("Backfilled hours evaluated", len(eval_df))
        if not eval_df.empty:
            t3.metric(
                "Rolling MAE",
                f"{eval_df['absolute_error'].mean():.2f}%",
                delta=f"MAPE {eval_df['percentage_error'].mean():.1f}%",
            )
            fig_eval = go.Figure()
            fig_eval.add_trace(
                go.Scatter(
                    x=eval_df["target_timestamp"],
                    y=eval_df["actual_value"],
                    mode="lines+markers",
                    name="Actual CPU (%)",
                    line=dict(color="steelblue"),
                )
            )
            fig_eval.add_trace(
                go.Scatter(
                    x=eval_df["target_timestamp"],
                    y=eval_df["predicted_value"],
                    mode="lines+markers",
                    name="Predicted CPU (%)",
                    line=dict(color="firebrick", dash="dash"),
                )
            )
            fig_eval.update_layout(
                height=340,
                margin=dict(l=10, r=10, t=30, b=10),
                yaxis_title="CPU avg (%)",
                legend=dict(orientation="h", y=1.1),
            )
            st.plotly_chart(fig_eval, use_container_width=True)
        else:
            t3.metric("Rolling MAE", "N/A")
            st.info(
                "Prediction files exist, but no target timestamps overlap with observed history yet. "
                "Run `daily_pipeline.py` once new hours arrive to backfill actuals."
            )

        st.subheader("Logged Forecast Runs")
        st.dataframe(runs_df, use_container_width=True)


# --------------------------------------------------------------------------- #
# Tab 4: Data Contract & Governance
# --------------------------------------------------------------------------- #
with tab_governance:
    raw_for_contract = history.reset_index()
    contract_result = validate_contract(raw_for_contract)
    if contract_result.passed:
        st.success("Data Contract Validation: PASSED (0 errors)")
    else:
        st.error(contract_result.report())

    st.subheader("Active Data & Pricing Provenance")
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
    st.subheader("Column Schema & Leakage Classification")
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
