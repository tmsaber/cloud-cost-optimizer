"""
nab_loader.py

Loads curated AWS CloudWatch CPU/ASG traces from Numenta's Anomaly Benchmark
(numenta/NAB) and converts 5-minute `(timestamp, value)` traces into the
hourly schema enforced by `src/data/contract.py`.

Because NAB contains only CPU utilization (no Spot prices), Spot prices are
paired deterministically via `src/ingest_aws_data.py` so the downstream
forecasting and cost-optimization modules can be validated on real AWS load
patterns without live AWS credentials.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

from src.data.contract import validate_contract
from src.ingest_aws_data import aggregate_spot_prices, mock_spot_price_series

REPO_ROOT = Path(__file__).resolve().parents[2]
NAB_RAW_DIR = REPO_ROOT / "data" / "raw" / "nab"
NAB_RAW_BASE_URL = "https://raw.githubusercontent.com/numenta/NAB/master"


@dataclass(frozen=True)
class NabDatasetSpec:
    key: str
    repo_path: str
    description: str
    anomaly_timestamps: tuple[str, ...]


NAB_DATASETS: dict[str, NabDatasetSpec] = {
    "ec2_5f5533": NabDatasetSpec(
        key="ec2_5f5533",
        repo_path="data/realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv",
        description="EC2 CPU utilization with strong 24h seasonality (14 days, 337h).",
        anomaly_timestamps=("2014-02-19 00:22:00", "2014-02-24 18:37:00"),
    ),
    "grok_asg": NabDatasetSpec(
        key="grok_asg",
        repo_path="data/realAWSCloudwatch/grok_asg_anomaly.csv",
        description="AWS Auto Scaling Group trace with 24h cycle + 3 anomalies (16 days, 386h).",
        anomaly_timestamps=(
            "2014-01-20 08:30:00",
            "2014-01-21 10:45:00",
            "2014-01-29 00:45:00",
        ),
    ),
    "asg_misconfig": NabDatasetSpec(
        key="asg_misconfig",
        repo_path="data/realKnownCause/cpu_utilization_asg_misconfiguration.csv",
        description="AWS ASG-average CPU with 2 documented regime shifts (62.7 days, 1,505h).",
        anomaly_timestamps=("2014-07-12 02:04:00", "2014-07-14 21:44:00"),
    ),
    "ec2_ac20cd": NabDatasetSpec(
        key="ec2_ac20cd",
        repo_path="data/realAWSCloudwatch/ec2_cpu_utilization_ac20cd.csv",
        description="High-volatility EC2 CPU reaching ~100% with spike anomaly (14 days, 337h).",
        anomaly_timestamps=("2014-04-15 00:49:00",),
    ),
}

DEFAULT_NAB_SUITE = ("ec2_5f5533", "grok_asg", "asg_misconfig")


def fetch_nab_csv(
    dataset_key: str,
    cache_dir: Path | None = None,
    force_download: bool = False,
) -> pd.DataFrame:
    """Downloads (and caches) a curated NAB CSV as a raw DataFrame."""
    if dataset_key not in NAB_DATASETS:
        raise KeyError(
            f"Unknown NAB dataset {dataset_key!r}. Choose from {sorted(NAB_DATASETS)}."
        )

    spec = NAB_DATASETS[dataset_key]
    target_dir = cache_dir or NAB_RAW_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    local_path = target_dir / f"{dataset_key}.csv"

    if force_download or not local_path.exists():
        url = f"{NAB_RAW_BASE_URL}/{spec.repo_path}"
        with urlopen(url, timeout=30) as resp:  # noqa: S310 (fixed https github raw URL)
            local_path.write_bytes(resp.read())

    return pd.read_csv(local_path, parse_dates=["timestamp"])


def nab_to_hourly_contract_df(
    raw_df: pd.DataFrame,
    instance_types: list[str] | None = None,
    availability_zones: list[str] | None = None,
) -> pd.DataFrame:
    """
    Resamples a 5-minute NAB `(timestamp, value)` DataFrame into a strict `1h`
    UTC DataFrame passing `validate_contract()`, pairing deterministic Spot
    prices across the same timestamp range.
    """
    if not {"timestamp", "value"}.issubset(raw_df.columns):
        raise ValueError("NAB raw DataFrame must contain 'timestamp' and 'value' columns.")

    df = raw_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").set_index("timestamp")

    hourly_cpu = pd.DataFrame(
        {
            "cpu_avg": df["value"].resample("1h").mean(),
            "cpu_max": df["value"].resample("1h").max(),
        }
    )

    full_idx = pd.date_range(hourly_cpu.index.min(), hourly_cpu.index.max(), freq="1h", tz="UTC")
    hourly_cpu = hourly_cpu.reindex(full_idx)
    for col in ("cpu_avg", "cpu_max"):
        hourly_cpu[col] = (
            hourly_cpu[col].interpolate(method="time", limit=6).bfill().ffill().clip(0.0, 100.0)
        )
    # Ensure cpu_max >= cpu_avg even after independent clipping/interpolation
    hourly_cpu["cpu_max"] = hourly_cpu[["cpu_avg", "cpu_max"]].max(axis=1)

    itypes = instance_types or ["c5.xlarge", "m5.xlarge"]
    azs = availability_zones or ["us-east-1a", "us-east-1b"]
    spot_raw = mock_spot_price_series(
        start=full_idx.min().to_pydatetime(),
        end=full_idx.max().to_pydatetime(),
        instance_types=itypes,
        azs=azs,
    )
    spot_agg = aggregate_spot_prices(spot_raw).set_index("timestamp")

    merged = hourly_cpu.join(spot_agg[["spot_price_avg", "spot_price_max"]], how="left")
    for col in ("spot_price_avg", "spot_price_max"):
        merged[col] = merged[col].ffill().bfill()

    merged["hour_of_day"] = merged.index.hour.astype(int)
    merged["day_of_week"] = merged.index.dayofweek.astype(int)
    merged["is_weekend"] = (merged["day_of_week"] >= 5).astype(int)

    out = merged.reset_index().rename(columns={"index": "timestamp"})
    result = validate_contract(out)
    if not result.passed:
        raise ValueError(f"NAB hourly conversion failed data contract:\n{result.report()}")
    return out
