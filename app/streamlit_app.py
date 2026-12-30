"""
streamlit_app.py

Interactive dashboard for the Dynamic Energy & Cloud Cost Optimizer.

Wraps the forecasting, cost-optimization, prediction-tracking, and
data-contract modules into a multi-tab operational view:
  - Tab 1 (Forecast & Schedule): 24h SARIMAX CPU forecast, On-Demand vs Spot
    provisioning schedule, and hourly cost comparison with live fleet/safety
    overrides.
  - Tab 2 (Forecast Tracking): Backfilled actuals vs predicted CPU% and
    rolling MAE/MAPE across historical `data/predictions/forecast_*.csv` runs.
  - Tab 3 (Governance & Contract): Live data-contract validation status and
    column forecast-time availability classification.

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
    price_schedule,
    summarize_savings,
)
from src.data.contract import CONTRACT, check_freshness, validate_contract  # noqa: E402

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
def _run_pipeline(
    csv_path: str,
    model_path: str,
    csv_mtime: float,
    model_mtime: float,
    config_dict: dict,
):
    history = _load_history(csv_path, csv_mtime)
    spec = _load_model_spec(model_path, model_mtime)
    config = OptimizerConfig(**config_dict)

    point_forecast, conf_int = forecast_cpu(
        history,
        spec,
        config.forecast_horizon_hours,
        allow_persisted_spot=config.allow_persisted_spot_exog,
    )
    schedule = build_schedule(history, spec, config)
    priced = price_schedule(schedule, config)
    summary = summarize_savings(priced)

    return history, spec, point_forecast, conf_int, priced, summary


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
# Sidebar — Fleet, pricing & safety configuration
# --------------------------------------------------------------------------- #
st.sidebar.header("Fleet & Pricing Assumptions")
st.sidebar.caption(
    "Override these defaults with your real fleet size, AWS On-Demand pricing, "
    "and Spot risk tolerance."
)

instance_type = st.sidebar.text_input("Instance type", value="c5.xlarge")
on_demand_price = st.sidebar.number_input(
    "On-Demand price ($/hour)",
    min_value=0.0,
    value=0.17,
    step=0.01,
    format="%.3f",
    help="Check https://aws.amazon.com/ec2/pricing/on-demand/ for your region's current rate.",
)
current_fleet_size = st.sidebar.number_input(
    "Current fleet size (instances)",
    min_value=1,
    value=4,
    step=1,
    help="How many instances are running in your ASG right now.",
)
target_utilization = st.sidebar.slider(
    "Target CPU utilization ceiling (%)",
    min_value=30,
    max_value=95,
    value=70,
    step=5,
    help="Capacity is sized so forecasted CPU shouldn't exceed this.",
)
baseline_mode_label = st.sidebar.radio(
    "On-Demand floor sizing mode",
    options=[
        "95% CI lower bound (max Spot savings)",
        "Point forecast (expected load guaranteed)",
    ],
    index=0,
    help="Lower bound maximizes Spot share; Point forecast guarantees expected load on On-Demand.",
)
baseline_mode = "lower" if baseline_mode_label.startswith("95%") else "point"

st.sidebar.divider()
csv_path = st.sidebar.text_input("Hourly metrics CSV path", value=DEFAULT_CSV_PATH)
model_path = st.sidebar.text_input("Trained model path", value=DEFAULT_MODEL_PATH)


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

config_dict = dict(
    instance_type=instance_type,
    on_demand_price_per_hour=on_demand_price,
    current_fleet_size=int(current_fleet_size),
    target_utilization_pct=float(target_utilization),
    forecast_horizon_hours=24,
    baseline_mode=baseline_mode,
    allow_persisted_spot_exog=allow_legacy_spot,
)

try:
    history, spec, point_forecast, conf_int, priced, summary = _run_pipeline(
        csv_path,
        model_path,
        pathlib.Path(csv_path).stat().st_mtime,
        pathlib.Path(model_path).stat().st_mtime,
        config_dict,
    )
except Exception as e:
    st.error(f"Pipeline failed to run: {e}")
    st.stop()


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
freshness = check_freshness(history, max_age_hours=6.0)

st.title("Dynamic Energy & Cloud Cost Optimizer")
st.caption(
    f"Data as of {freshness.last_timestamp}  |  "
    f"Model: SARIMAX{spec['order']}x{spec['seasonal_order']}  |  "
    f"Exogenous: {', '.join(spec['exog_columns'])}  |  "
    f"Converged: {spec.get('converged', 'unknown')}  |  "
    f"Floor mode: `{baseline_mode}`"
)

if not freshness.is_fresh:
    st.error(
        f"**Stale data warning:** {freshness.message} "
        "Re-run ingestion (`python src/ingest_aws_data.py --mock`) before relying on these forecasts.",
        icon="🚨",
    )

if allow_legacy_spot:
    st.warning(
        "Loaded model spec uses `spot_price_avg` as an exogenous input (persisted "
        "flat forward). Retrain or run `daily_pipeline.py --refit` for strict "
        "forecast-time cleanliness.",
        icon="⚠️",
    )

tab_schedule, tab_tracking, tab_governance = st.tabs(
    ["Forecast & Schedule", "Model Tracking", "Data Contract & Governance"]
)


# --------------------------------------------------------------------------- #
# Tab 1: Forecast & Provisioning Schedule
# --------------------------------------------------------------------------- #
with tab_schedule:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("24h naive (all On-Demand) cost", f"${summary['naive_all_on_demand_cost']:.2f}")
    col2.metric("24h optimized cost", f"${summary['optimized_cost']:.2f}")
    col3.metric(
        "Savings",
        f"${summary['total_savings']:.2f}",
        delta=f"{summary['savings_pct']:.1f}%",
    )
    col4.metric(
        "Avg instances/hr",
        f"{summary['avg_on_demand_instances'] + summary['avg_spot_instances']:.1f}",
        delta=f"{summary['avg_spot_instances']:.1f} on Spot",
    )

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
        height=380,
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
        height=340,
        margin=dict(l=10, r=10, t=30, b=10),
        yaxis_title="Instance count",
        legend=dict(orientation="h", y=1.1),
    )
    st.plotly_chart(fig_schedule, use_container_width=True)

    st.subheader("Hourly Cost: Optimized vs Naive All-On-Demand")
    fig_cost = go.Figure()
    fig_cost.add_trace(
        go.Scatter(
            x=priced.index,
            y=priced["naive_all_on_demand_cost"],
            mode="lines+markers",
            name="Naive (all On-Demand)",
            line=dict(color="steelblue"),
        )
    )
    fig_cost.add_trace(
        go.Scatter(
            x=priced.index,
            y=priced["optimized_total_cost"],
            mode="lines+markers",
            name="Optimized (On-Demand + Spot)",
            line=dict(color="darkorange"),
            fill="tonexty",
            fillcolor="rgba(34,139,34,0.15)",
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
            "spot_price_assumed",
            "on_demand_cost",
            "spot_cost",
            "optimized_total_cost",
            "naive_all_on_demand_cost",
            "savings",
        ]
        st.dataframe(priced[display_cols].round(3), use_container_width=True)

        csv_download = priced[display_cols].to_csv().encode("utf-8")
        st.download_button(
            "Download schedule as CSV",
            data=csv_download,
            file_name="provisioning_schedule.csv",
            mime="text/csv",
        )


# --------------------------------------------------------------------------- #
# Tab 2: Forecast Accuracy & Backfill Tracking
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
# Tab 3: Data Contract & Governance
# --------------------------------------------------------------------------- #
with tab_governance:
    raw_for_contract = history.reset_index()
    contract_result = validate_contract(raw_for_contract)
    if contract_result.passed:
        st.success("Data Contract Validation: PASSED (0 errors)")
    else:
        st.error(contract_result.report())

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
    "**Known limitations:** (1) Spot price used to price Spot burst hours is "
    "persisted forward from the last observed value, not forecast. "
    "(2) On-Demand price and fleet size in the sidebar are user-supplied "
    "assumptions, not pulled from your AWS account automatically. "
    "(3) Mock datasets generate CPU and Spot price independently."
)
