"""
ingest_aws_data.py

Production-grade AWS data ingestion for the Dynamic Energy & Cloud Cost
Optimizer.

Pulls two data sources and merges them into a single hourly-indexed CSV:

  1. CloudWatch CPUUtilization (Average + Maximum) aggregated across the
     EC2 instances belonging to a target Auto Scaling Group.
  2. EC2 Spot price history for the instance types actually used by that
     ASG, across its Availability Zones.

Usage
-----
    python src/ingest_aws_data.py --asg-name my-prod-asg
    python src/ingest_aws_data.py --mock                 # no AWS creds needed
    python src/ingest_aws_data.py --mock --lookback-days 14

Design notes
------------
- All AWS calls go through `tenacity` retry/backoff to survive API
  throttling (CloudWatch and EC2 both rate-limit aggressively).
- `--mock` generates structurally realistic boto3 response dicts so the
  rest of the pipeline (cleaning, SARIMAX, dashboard) can be developed
  and tested without live AWS access or cost.
- ASG aggregation strategy: we don't average CPU across *fleet-wide*
  CloudWatch metrics naively (AWS doesn't expose a single "ASG CPU"
  metric out of the box). Instead we:
    a) Resolve the ASG's current instance IDs via
       `autoscaling:DescribeAutoScalingGroups`.
    b) Pull per-instance `AWS/EC2` CPUUtilization for each instance ID
       via `GetMetricData` (batched, one query per instance, executed
       in a single API call using the metric-math-free multi-query
       form).
    c) Aggregate across instances per timestamp (mean -> Average,
       max -> Maximum) to approximate a cluster-level utilization
       series. This is intentionally an approximation: instances churn
       in and out of the ASG over the lookback window, so this is a
       best-effort reconstruction, not a perfect fleet history. This
       caveat is documented in the README and should be called out in
       any commercial pitch of the tool.
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.provenance import DataProvenance, SourceKind

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("ingest_aws_data")

RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
MOCK_EPOCH = datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc)


# --------------------------------------------------------------------------- #
# CLI / config
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    load_dotenv(REPO_ROOT / ".env")

    p = argparse.ArgumentParser(description="Ingest ASG CloudWatch + Spot price data.")
    p.add_argument("--asg-name", default=os.getenv("ASG_NAME", "my-production-asg"))
    p.add_argument(
        "--instance-types",
        default=os.getenv("INSTANCE_TYPES", "c5.xlarge,m5.xlarge"),
        help="Comma-separated instance types (fallback if ASG lookup fails or in --mock mode).",
    )
    p.add_argument(
        "--availability-zones",
        default=os.getenv("AVAILABILITY_ZONES", "us-east-1a,us-east-1b"),
        help="Comma-separated AZs (fallback if ASG lookup fails or in --mock mode).",
    )
    p.add_argument("--region", default=os.getenv("AWS_DEFAULT_REGION", "us-east-1"))
    p.add_argument("--lookback-days", type=int, default=int(os.getenv("LOOKBACK_DAYS", 30)))
    p.add_argument("--period-seconds", type=int, default=int(os.getenv("PERIOD_SECONDS", 3600)))
    p.add_argument(
        "--mock",
        "--dry-run",
        dest="mock",
        action="store_true",
        help="Generate realistic synthetic AWS responses instead of calling AWS.",
    )
    p.add_argument(
        "--output",
        default=str(PROCESSED_DIR / "cloud_metrics_hourly.csv"),
        help="Path for the final merged hourly CSV.",
    )
    return p.parse_args()


def has_aws_credentials() -> bool:
    """Cheap local check — does NOT guarantee the creds are valid/authorized."""
    if os.getenv("AWS_PROFILE"):
        return True
    if os.getenv("AWS_ACCESS_KEY_ID") and os.getenv("AWS_SECRET_ACCESS_KEY"):
        return True
    return Path.home().joinpath(".aws", "credentials").exists()


# --------------------------------------------------------------------------- #
# boto3 client factory (lazy import so --mock never requires boto3 creds)
# --------------------------------------------------------------------------- #
def get_boto3_clients(region: str):
    import boto3  # local import: not needed at all in --mock mode

    session_kwargs = {"region_name": region}
    if os.getenv("AWS_PROFILE"):
        session = boto3.Session(profile_name=os.getenv("AWS_PROFILE"), **session_kwargs)
    else:
        session = boto3.Session(**session_kwargs)

    return {
        "autoscaling": session.client("autoscaling"),
        "cloudwatch": session.client("cloudwatch"),
        "ec2": session.client("ec2"),
    }


def _is_retryable_aws_error(exc: BaseException) -> bool:
    """Retry only transient AWS throttling/network errors, never validation bugs."""
    from botocore.exceptions import (
        ClientError,
        ConnectTimeoutError,
        EndpointConnectionError,
        ReadTimeoutError,
    )

    if isinstance(
        exc,
        (EndpointConnectionError, ConnectTimeoutError, ReadTimeoutError, ConnectionError, TimeoutError),
    ):
        return True
    if isinstance(exc, ClientError):
        code = exc.response.get("Error", {}).get("Code", "")
        return code in {
            "Throttling",
            "ThrottlingException",
            "RequestLimitExceeded",
            "TooManyRequestsException",
            "InternalError",
            "ServiceUnavailable",
        }
    return False


RETRYABLE = retry(
    reraise=True,
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    retry=retry_if_exception(_is_retryable_aws_error),
)


# --------------------------------------------------------------------------- #
# Step A: resolve ASG -> instance IDs, instance types, AZs
# --------------------------------------------------------------------------- #
@RETRYABLE
def describe_asg(clients, asg_name: str) -> dict:
    resp = clients["autoscaling"].describe_auto_scaling_groups(
        AutoScalingGroupNames=[asg_name]
    )
    groups = resp.get("AutoScalingGroups", [])
    if not groups:
        raise ValueError(f"ASG '{asg_name}' not found in this account/region.")
    return groups[0]


def resolve_asg_topology(clients, asg_name: str, fallback_types: list[str], fallback_azs: list[str]):
    """Returns (instance_ids, instance_types, availability_zones)."""
    asg = describe_asg(clients, asg_name)

    instance_ids = [i["InstanceId"] for i in asg.get("Instances", []) if i.get("LifecycleState") == "InService"]
    azs = sorted({i["AvailabilityZone"] for i in asg.get("Instances", [])}) or fallback_azs

    instance_types = fallback_types
    mip = asg.get("MixedInstancesPolicy")
    if mip:
        overrides = mip.get("LaunchTemplate", {}).get("Overrides", [])
        types_from_mip = [o["InstanceType"] for o in overrides if "InstanceType" in o]
        if types_from_mip:
            instance_types = types_from_mip

    if not instance_ids:
        log.warning("ASG '%s' has no InService instances right now; spot pricing will "
                     "still be pulled for the configured instance types, but the CPU "
                     "series will be empty.", asg_name)

    return instance_ids, instance_types, azs


# --------------------------------------------------------------------------- #
# Step B: CloudWatch CPUUtilization across ASG instances
# --------------------------------------------------------------------------- #
@RETRYABLE
def fetch_cpu_metric_data(clients, instance_ids: list[str], start: datetime, end: datetime, period: int) -> pd.DataFrame:
    if not instance_ids:
        return pd.DataFrame(columns=["timestamp", "cpu_avg", "cpu_max"])

    queries = []
    for idx, iid in enumerate(instance_ids):
        for stat in ("Average", "Maximum"):
            queries.append(
                {
                    "Id": f"i{idx}_{stat.lower()}",
                    "MetricStat": {
                        "Metric": {
                            "Namespace": "AWS/EC2",
                            "MetricName": "CPUUtilization",
                            "Dimensions": [{"Name": "InstanceId", "Value": iid}],
                        },
                        "Period": period,
                        "Stat": stat,
                    },
                    "ReturnData": True,
                }
            )

    all_results: dict[str, list] = {}
    for i in range(0, len(queries), 500):
        chunk = queries[i : i + 500]
        paginator_start, paginator_end = start, end
        next_token = None
        while True:
            kwargs = dict(
                MetricDataQueries=chunk,
                StartTime=paginator_start,
                EndTime=paginator_end,
                ScanBy="TimestampAscending",
            )
            if next_token:
                kwargs["NextToken"] = next_token
            resp = clients["cloudwatch"].get_metric_data(**kwargs)
            for r in resp["MetricDataResults"]:
                all_results.setdefault(r["Id"], {"timestamps": [], "values": []})
                all_results[r["Id"]]["timestamps"].extend(r["Timestamps"])
                all_results[r["Id"]]["values"].extend(r["Values"])
            next_token = resp.get("NextToken")
            if not next_token:
                break

    avg_frames = []
    max_frames = []
    for idx, iid in enumerate(instance_ids):
        for stat, col, target_list in (
            ("average", "cpu_avg", avg_frames),
            ("maximum", "cpu_max", max_frames),
        ):
            key = f"i{idx}_{stat}"
            data = all_results.get(key, {"timestamps": [], "values": []})
            if not data["timestamps"]:
                continue
            df = pd.DataFrame({"timestamp": data["timestamps"], col: data["values"]})
            df["instance_id"] = iid
            target_list.append(df.set_index(["timestamp", "instance_id"])[[col]])

    if not avg_frames and not max_frames:
        return pd.DataFrame(columns=["timestamp", "cpu_avg", "cpu_max"])

    cols = []
    if avg_frames:
        cols.append(pd.concat(avg_frames, axis=0))
    if max_frames:
        cols.append(pd.concat(max_frames, axis=0))

    merged = pd.concat(cols, axis=1)
    for col in ("cpu_avg", "cpu_max"):
        if col not in merged.columns:
            merged[col] = float("nan")

    merged = merged.groupby(level="timestamp").agg(
        cpu_avg=("cpu_avg", "mean"),
        cpu_max=("cpu_max", "max"),
    )
    merged = merged.reset_index().sort_values("timestamp")
    merged["timestamp"] = pd.to_datetime(merged["timestamp"], utc=True)
    return merged


# --------------------------------------------------------------------------- #
# Step C: EC2 Spot price history
# --------------------------------------------------------------------------- #
@RETRYABLE
def fetch_spot_price_history(clients, instance_types: list[str], azs: list[str], start: datetime, end: datetime) -> pd.DataFrame:
    rows = []
    paginator = clients["ec2"].get_paginator("describe_spot_price_history")
    paginate_kwargs: dict = {
        "InstanceTypes": instance_types,
        "ProductDescriptions": ["Linux/UNIX"],
        "StartTime": start,
        "EndTime": end,
    }
    if azs and len(azs) == 1:
        paginate_kwargs["AvailabilityZone"] = azs[0]

    for page in paginator.paginate(**paginate_kwargs):
        for entry in page["SpotPriceHistory"]:
            if azs and entry["AvailabilityZone"] not in azs:
                continue
            rows.append(
                {
                    "timestamp": entry["Timestamp"],
                    "instance_type": entry["InstanceType"],
                    "availability_zone": entry["AvailabilityZone"],
                    "spot_price": float(entry["SpotPrice"]),
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["timestamp", "spot_price_avg", "spot_price_max"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


# --------------------------------------------------------------------------- #
# Mock data generators (--mock / --dry-run)
# --------------------------------------------------------------------------- #
def _floor_utc_hour(dt: datetime) -> pd.Timestamp:
    ts = pd.Timestamp(dt)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts.floor("h")


def mock_cpu_series(start: datetime, end: datetime, period: int, seed: int = 42) -> pd.DataFrame:
    start_h = _floor_utc_hour(start)
    end_h = _floor_utc_hour(end)
    timestamps = pd.date_range(start_h, end_h, freq=f"{period}s", tz="UTC")
    rows = []
    for ts in timestamps:
        hour = ts.hour
        dow = ts.dayofweek
        base = 25 + 35 * max(0, 1 - abs(hour - 14) / 10)
        weekday_boost = 10 if dow < 5 else -8
        ts_rng = random.Random(f"cpu-{seed}-{int(ts.timestamp())}")
        noise = ts_rng.gauss(0, 4)
        cpu_avg = max(2, min(98, base + weekday_boost + noise))
        cpu_max = max(cpu_avg, min(100, cpu_avg + abs(ts_rng.gauss(8, 4))))
        rows.append({"timestamp": ts, "cpu_avg": round(cpu_avg, 2), "cpu_max": round(cpu_max, 2)})
    return pd.DataFrame(rows)


def mock_spot_price_series(start: datetime, end: datetime, instance_types: list[str], azs: list[str], seed: int = 7) -> pd.DataFrame:
    """
    Generates a deterministic, mean-reverting synthetic spot price series.
    Simulates from a fixed epoch (MOCK_EPOCH) up to `end` with per-step noise
    keyed by (seed, instance_type, az, timestamp), then slices to [start, end]
    so overlapping windows produce identical prices.
    """
    base_prices = {"c5.xlarge": 0.068, "m5.xlarge": 0.075, "c5.2xlarge": 0.136, "m5.2xlarge": 0.150}
    start_h = _floor_utc_hour(start)
    end_h = _floor_utc_hour(end)
    epoch_h = _floor_utc_hour(MOCK_EPOCH)
    walk_start = min(epoch_h, start_h)

    timestamps = pd.date_range(walk_start, end_h, freq="1h", tz="UTC")
    reversion_speed = 0.05  # fraction of the gap to `base` closed each hour
    rows = []
    for itype in instance_types:
        base = base_prices.get(itype, 0.08)
        for az in azs:
            price = base
            for ts in timestamps:
                step_rng = random.Random(f"spot-{seed}-{itype}-{az}-{int(ts.timestamp())}")
                price = price + reversion_speed * (base - price) + step_rng.gauss(0, base * 0.02)
                price = max(0.01, price)

                reported_price = price
                if step_rng.random() < 0.01:
                    reported_price = price * step_rng.uniform(1.3, 2.2)

                if ts >= start_h:
                    rows.append(
                        {
                            "timestamp": ts,
                            "instance_type": itype,
                            "availability_zone": az,
                            "spot_price": round(reported_price, 5),
                        }
                    )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Cleaning / merge / resample
# --------------------------------------------------------------------------- #
def aggregate_spot_prices(spot_df: pd.DataFrame) -> pd.DataFrame:
    if spot_df.empty:
        return pd.DataFrame(columns=["timestamp", "spot_price_avg", "spot_price_max"])
    hourly = spot_df.copy()
    hourly["timestamp"] = hourly["timestamp"].dt.floor("h")
    agg = hourly.groupby("timestamp").agg(
        spot_price_avg=("spot_price", "mean"),
        spot_price_max=("spot_price", "max"),
    ).reset_index()
    return agg


def aggregate_spot_prices_by_target(
    spot_df: pd.DataFrame,
    price_source: SourceKind = SourceKind.MOCK_SIMULATED,
) -> pd.DataFrame:
    """
    Aggregates raw Spot history per `(timestamp, instance_type, availability_zone)`
    hourly bucket instead of collapsing across heterogeneous instance types/AZs.
    """
    cols = [
        "timestamp",
        "instance_type",
        "availability_zone",
        "spot_price_avg",
        "spot_price_max",
        "price_source",
    ]
    if spot_df.empty:
        return pd.DataFrame(columns=cols)

    hourly = spot_df.copy()
    hourly["timestamp"] = pd.to_datetime(hourly["timestamp"], utc=True).dt.floor("h")
    agg = (
        hourly.groupby(["timestamp", "instance_type", "availability_zone"], as_index=False)
        .agg(
            spot_price_avg=("spot_price", "mean"),
            spot_price_max=("spot_price", "max"),
        )
        .sort_values(["timestamp", "instance_type", "availability_zone"])
        .reset_index(drop=True)
    )
    agg["price_source"] = price_source.value
    return agg


def build_hourly_index(start: datetime, end: datetime) -> pd.DataFrame:
    idx = pd.date_range(start.replace(minute=0, second=0, microsecond=0), end, freq="1h", tz="UTC")
    return pd.DataFrame({"timestamp": idx})


def merge_and_clean(cpu_df: pd.DataFrame, spot_agg_df: pd.DataFrame, start: datetime, end: datetime) -> pd.DataFrame:
    scaffold = build_hourly_index(start, end)

    cpu_df = cpu_df.copy()
    if not cpu_df.empty:
        cpu_df["timestamp"] = cpu_df["timestamp"].dt.floor("h")
        cpu_df = cpu_df.groupby("timestamp", as_index=False).agg(cpu_avg=("cpu_avg", "mean"), cpu_max=("cpu_max", "max"))

    merged = scaffold.merge(cpu_df, on="timestamp", how="left")
    merged = merged.merge(spot_agg_df, on="timestamp", how="left")

    merged = merged.sort_values("timestamp").set_index("timestamp")

    for col in ("cpu_avg", "cpu_max"):
        if col in merged:
            merged[col] = merged[col].interpolate(method="time", limit=6).bfill().ffill()
    for col in ("spot_price_avg", "spot_price_max"):
        if col in merged:
            merged[col] = merged[col].ffill().bfill()

    merged["hour_of_day"] = merged.index.hour
    merged["day_of_week"] = merged.index.dayofweek
    merged["is_weekend"] = (merged["day_of_week"] >= 5).astype(int)

    merged = merged.reset_index()
    return merged


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def run_ingestion(
    asg_name: str,
    instance_types: list[str],
    availability_zones: list[str],
    region: str = "us-east-1",
    lookback_days: int = 30,
    period_seconds: int = 3600,
    mock: bool = False,
    output_path: Path | str | None = None,
    raw_dir: Path | str | None = None,
    now: datetime | None = None,
) -> pd.DataFrame:
    """Executes ingestion end-to-end (usable both from CLI and daily_pipeline)."""
    raw_path = Path(raw_dir) if raw_dir else RAW_DIR
    out_path = Path(output_path) if output_path else (PROCESSED_DIR / "cloud_metrics_hourly.csv")
    raw_path.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ref_now = now if now is not None else datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    else:
        ref_now = ref_now.astimezone(timezone.utc)

    use_mock = mock or not has_aws_credentials()
    if use_mock:
        end = ref_now.replace(minute=0, second=0, microsecond=0)
    else:
        end = ref_now
    start = end - timedelta(days=lookback_days)
    if mock:
        log.info("Running in explicit --mock mode.")
    elif use_mock:
        log.warning(
            "No AWS credentials detected — falling back to mock mode. "
            "Pass --mock explicitly to silence this warning, or configure "
            "credentials (see .env.example / README) to pull live data."
        )

    if use_mock:
        log.info("Generating synthetic CPU series for %s -> %s", start, end)
        cpu_df = mock_cpu_series(start, end, period_seconds)
        log.info("Generating synthetic spot price series for %s across %s", instance_types, availability_zones)
        spot_raw = mock_spot_price_series(start, end, instance_types, availability_zones)
    else:
        log.info("Connecting to AWS in region %s", region)
        clients = get_boto3_clients(region)

        log.info("Resolving ASG topology for '%s'", asg_name)
        instance_ids, instance_types, availability_zones = resolve_asg_topology(
            clients, asg_name, instance_types, availability_zones
        )
        log.info(
            "ASG instances: %d | instance types: %s | AZs: %s",
            len(instance_ids),
            instance_types,
            availability_zones,
        )

        log.info("Fetching CloudWatch CPUUtilization (%d days, %ds period)", lookback_days, period_seconds)
        cpu_df = fetch_cpu_metric_data(clients, instance_ids, start, end, period_seconds)

        log.info("Fetching EC2 spot price history")
        spot_raw = fetch_spot_price_history(clients, instance_types, availability_zones, start, end)

    cpu_raw_path = raw_path / "cpu_utilization_raw.csv"
    spot_raw_path = raw_path / "spot_price_history_raw.csv"
    cpu_df.to_csv(cpu_raw_path, index=False)
    spot_raw.to_csv(spot_raw_path, index=False)
    log.info("Raw data written: %s, %s", cpu_raw_path, spot_raw_path)

    spot_agg_df = aggregate_spot_prices(spot_raw)
    final_df = merge_and_clean(cpu_df, spot_agg_df, start, end)

    source_kind = SourceKind.MOCK_SIMULATED if use_mock else SourceKind.AWS_LIVE
    spot_by_target_df = aggregate_spot_prices_by_target(spot_raw, price_source=source_kind)
    spot_by_target_path = out_path.parent / "spot_prices_hourly.csv"
    spot_by_target_df.to_csv(spot_by_target_path, index=False)

    provenance = DataProvenance(
        cpu_source=source_kind,
        spot_source=source_kind,
        on_demand_source=SourceKind.STATIC_CATALOG_ESTIMATE,
        region=region,
    )
    provenance_path = out_path.parent / "ingestion_metadata.json"
    provenance.save(provenance_path)

    missing_report = final_df.isna().mean().round(3)
    log.info("Post-merge missing-value fraction per column:\n%s", missing_report.to_string())

    final_df.to_csv(out_path, index=False)
    log.info(
        "Wrote %d hourly rows to %s (source=%s) and %d per-type/AZ Spot rows to %s",
        len(final_df),
        out_path,
        source_kind.value,
        len(spot_by_target_df),
        spot_by_target_path,
    )
    log.info("Columns: %s", list(final_df.columns))
    return final_df


def main() -> int:
    args = parse_args()
    instance_types = [t.strip() for t in args.instance_types.split(",") if t.strip()]
    azs = [a.strip() for a in args.availability_zones.split(",") if a.strip()]
    run_ingestion(
        asg_name=args.asg_name,
        instance_types=instance_types,
        availability_zones=azs,
        region=args.region,
        lookback_days=args.lookback_days,
        period_seconds=args.period_seconds,
        mock=args.mock,
        output_path=args.output,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
