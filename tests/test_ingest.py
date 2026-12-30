"""
Tests for src/ingest_aws_data.py (both pure helpers and moto-mocked AWS APIs).
Run with: pytest tests/test_ingest.py -v
"""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import boto3
import pandas as pd
import pytest
from moto import mock_aws

from src.data.contract import validate_contract
from src.data.provenance import DataProvenance, SourceKind
from ingest_aws_data import (
    aggregate_spot_prices,
    aggregate_spot_prices_by_target,
    build_hourly_index,
    describe_asg,
    fetch_cpu_metric_data,
    fetch_spot_price_history,
    merge_and_clean,
    mock_cpu_series,
    mock_spot_price_series,
    resolve_asg_topology,
    run_ingestion,
)


def _window(days=3):
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    return start, end


def test_build_hourly_index_has_no_gaps():
    start, end = _window(2)
    idx = build_hourly_index(start, end)
    diffs = idx["timestamp"].diff().dropna().unique()
    assert len(diffs) == 1
    assert diffs[0] == pd.Timedelta(hours=1)


def test_mock_cpu_series_within_bounds():
    start, end = _window(1)
    df = mock_cpu_series(start, end, period=3600)
    assert not df.empty
    assert df["cpu_avg"].between(0, 100).all()
    assert df["cpu_max"].between(0, 100).all()
    assert (df["cpu_max"] >= df["cpu_avg"]).all()


def test_spot_price_aggregation_is_hourly_and_positive():
    start, end = _window(1)
    raw = mock_spot_price_series(start, end, ["c5.xlarge"], ["us-east-1a"])
    agg = aggregate_spot_prices(raw)
    assert (agg["spot_price_avg"] > 0).all()
    assert (agg["spot_price_max"] >= agg["spot_price_avg"]).all()


def test_merge_and_clean_has_no_missing_values():
    start, end = _window(2)
    cpu_df = mock_cpu_series(start, end, period=3600)
    spot_raw = mock_spot_price_series(start, end, ["c5.xlarge"], ["us-east-1a"])
    spot_agg = aggregate_spot_prices(spot_raw)

    merged = merge_and_clean(cpu_df, spot_agg, start, end)

    assert merged.isna().sum().sum() == 0
    assert {"hour_of_day", "day_of_week", "is_weekend"}.issubset(merged.columns)
    assert merged["hour_of_day"].between(0, 23).all()
    assert merged["is_weekend"].isin([0, 1]).all()


@mock_aws
def test_fetch_cpu_metric_data_multi_instance_aggregates():
    cw = boto3.client("cloudwatch", region_name="us-east-1")
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    ts = now - timedelta(hours=1)

    for iid, avg_v, max_v in [("i-aaa", 40.0, 50.0), ("i-bbb", 60.0, 80.0)]:
        cw.put_metric_data(
            Namespace="AWS/EC2",
            MetricData=[
                {
                    "MetricName": "CPUUtilization",
                    "Dimensions": [{"Name": "InstanceId", "Value": iid}],
                    "Timestamp": ts,
                    "StatisticValues": {
                        "SampleCount": 1.0,
                        "Sum": avg_v,
                        "Minimum": avg_v - 5.0,
                        "Maximum": max_v,
                    },
                    "Unit": "Percent",
                }
            ],
        )

    clients = {"cloudwatch": cw}
    df = fetch_cpu_metric_data(clients, ["i-aaa", "i-bbb"], now - timedelta(hours=3), now, 3600)
    assert len(df) == 1
    assert df["cpu_avg"].iloc[0] == pytest.approx(50.0)
    assert df["cpu_max"].iloc[0] == pytest.approx(80.0)


@mock_aws
def test_fetch_spot_price_history_multi_az():
    ec2 = boto3.client("ec2", region_name="us-east-1")
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    df = fetch_spot_price_history(
        {"ec2": ec2},
        instance_types=["c5.xlarge"],
        azs=["us-east-1a", "us-east-1b"],
        start=now - timedelta(hours=2),
        end=now,
    )
    assert not df.empty
    assert set(df["availability_zone"]).issubset({"us-east-1a", "us-east-1b"})
    assert (df["spot_price"] > 0).all()


@mock_aws
def test_resolve_asg_topology_and_missing_asg():
    ec2 = boto3.client("ec2", region_name="us-east-1")
    asg = boto3.client("autoscaling", region_name="us-east-1")

    images = ec2.describe_images()["Images"]
    ami_id = images[0]["ImageId"]
    lt = ec2.create_launch_template(
        LaunchTemplateName="test-lt",
        LaunchTemplateData={"ImageId": ami_id, "InstanceType": "c5.xlarge"},
    )["LaunchTemplate"]

    asg.create_auto_scaling_group(
        AutoScalingGroupName="prod-asg",
        LaunchTemplate={"LaunchTemplateId": lt["LaunchTemplateId"], "Version": "$Latest"},
        MinSize=1,
        MaxSize=2,
        DesiredCapacity=1,
        AvailabilityZones=["us-east-1a"],
    )

    clients = {"autoscaling": asg}
    ids, types, azs = resolve_asg_topology(
        clients, "prod-asg", fallback_types=["m5.xlarge"], fallback_azs=["us-east-1b"]
    )
    assert len(ids) == 1
    assert types == ["m5.xlarge"]
    assert azs == ["us-east-1a"]

    with pytest.raises(ValueError, match="not found"):
        describe_asg(clients, "nonexistent-asg")


def test_deterministic_mock_stream_overlapping_windows(tmp_path):
    t1 = datetime(2026, 9, 20, 14, 37, 12, tzinfo=timezone.utc)
    t2 = t1 + timedelta(hours=48)

    df1 = run_ingestion(
        asg_name="mock-asg",
        instance_types=["c5.xlarge", "m5.xlarge"],
        availability_zones=["us-east-1a", "us-east-1b"],
        lookback_days=30,
        period_seconds=3600,
        mock=True,
        output_path=tmp_path / "out1.csv",
        raw_dir=tmp_path / "raw1",
        now=t1,
    )
    df2 = run_ingestion(
        asg_name="mock-asg",
        instance_types=["c5.xlarge", "m5.xlarge"],
        availability_zones=["us-east-1a", "us-east-1b"],
        lookback_days=30,
        period_seconds=3600,
        mock=True,
        output_path=tmp_path / "out2.csv",
        raw_dir=tmp_path / "raw2",
        now=t2,
    )

    # Whole-hour flooring
    assert (df1["timestamp"].dt.minute == 0).all()
    assert (df1["timestamp"].dt.second == 0).all()
    assert df1["timestamp"].max() == pd.Timestamp("2026-09-20 14:00:00+00:00")
    assert df2["timestamp"].max() == pd.Timestamp("2026-09-22 14:00:00+00:00")

    overlap = df1.merge(df2, on="timestamp", suffixes=("_1", "_2"))
    assert len(overlap) == 28 * 24 + 1  # 28 days + 1 inclusive endpoint
    for col in ("cpu_avg", "cpu_max", "spot_price_avg", "spot_price_max"):
        pd.testing.assert_series_equal(
            overlap[f"{col}_1"],
            overlap[f"{col}_2"],
            check_names=False,
        )


def test_granular_spot_prices_and_provenance_written(tmp_path):
    t = datetime(2026, 9, 20, 14, 0, tzinfo=timezone.utc)
    out_csv = tmp_path / "cloud_metrics_hourly.csv"
    df = run_ingestion(
        asg_name="mock-asg",
        instance_types=["c5.xlarge", "m5.xlarge"],
        availability_zones=["us-east-1a", "us-east-1b"],
        lookback_days=2,
        period_seconds=3600,
        mock=True,
        output_path=out_csv,
        raw_dir=tmp_path / "raw",
        now=t,
    )
    assert validate_contract(df).passed

    spot_target_path = tmp_path / "spot_prices_hourly.csv"
    meta_path = tmp_path / "ingestion_metadata.json"
    assert spot_target_path.exists()
    assert meta_path.exists()

    spot_targets = pd.read_csv(spot_target_path)
    assert set(spot_targets["instance_type"]) == {"c5.xlarge", "m5.xlarge"}
    assert set(spot_targets["availability_zone"]) == {"us-east-1a", "us-east-1b"}
    assert (spot_targets["price_source"] == SourceKind.MOCK_SIMULATED.value).all()

    prov = DataProvenance.load(meta_path)
    assert prov.cpu_source == SourceKind.MOCK_SIMULATED
    assert prov.spot_source == SourceKind.MOCK_SIMULATED
    assert prov.is_simulated is True

    # Also verify aggregate_spot_prices_by_target preserves per-target separation
    raw_spot = pd.DataFrame(
        {
            "timestamp": [t, t],
            "instance_type": ["c5.xlarge", "m5.xlarge"],
            "availability_zone": ["us-east-1a", "us-east-1b"],
            "spot_price": [0.06, 0.08],
        }
    )
    agg = aggregate_spot_prices_by_target(raw_spot, price_source=SourceKind.AWS_LIVE)
    assert len(agg) == 2
    assert (agg["price_source"] == "aws_live").all()
