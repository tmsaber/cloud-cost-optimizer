"""
Tests for src/data/contract.py.
Run with: pytest tests/test_contract.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest
from datetime import datetime, timedelta, timezone
from src.data.contract import assert_no_leakage, check_freshness, validate_contract


@pytest.fixture
def valid_df():
    idx = pd.date_range("2026-01-01", periods=48, freq="h", tz="UTC")
    return pd.DataFrame({
        "timestamp": idx,
        "cpu_avg": [50.0] * 48,
        "cpu_max": [60.0] * 48,
        "spot_price_avg": [0.07] * 48,
        "spot_price_max": [0.08] * 48,
        "hour_of_day": idx.hour,
        "day_of_week": idx.dayofweek,
        "is_weekend": (idx.dayofweek >= 5).astype(int),
    })


def test_valid_data_passes(valid_df):
    result = validate_contract(valid_df)
    assert result.passed
    assert result.errors == []


def test_duplicate_timestamp_fails(valid_df):
    df = valid_df.copy()
    df.loc[5, "timestamp"] = df.loc[4, "timestamp"]
    result = validate_contract(df)
    assert not result.passed
    assert any("duplicate" in e.lower() for e in result.errors)


def test_gap_fails(valid_df):
    df = valid_df.drop(index=10).reset_index(drop=True)
    result = validate_contract(df)
    assert not result.passed
    assert any("gap" in e.lower() for e in result.errors)


def test_out_of_range_fails(valid_df):
    df = valid_df.copy()
    df.loc[0, "cpu_avg"] = 150.0
    result = validate_contract(df)
    assert not result.passed
    assert any("cpu_avg" in e for e in result.errors)


def test_missing_value_fails(valid_df):
    df = valid_df.copy()
    df.loc[0, "spot_price_avg"] = None
    result = validate_contract(df)
    assert not result.passed
    assert any("missing value" in e.lower() for e in result.errors)


def test_missing_column_fails(valid_df):
    df = valid_df.drop(columns=["is_weekend"])
    result = validate_contract(df)
    assert not result.passed
    assert any("Missing expected columns" in e for e in result.errors)


def test_leakage_check_blocks_unknown_column():
    with pytest.raises(ValueError, match="UNKNOWN_AT_FORECAST_TIME"):
        assert_no_leakage(["spot_price_avg"])


def test_leakage_check_allows_known_columns():
    assert_no_leakage(["is_weekend", "hour_of_day", "day_of_week"])  # should not raise


def test_leakage_check_blocks_unrecognized_column():
    with pytest.raises(ValueError, match="not in the data contract"):
        assert_no_leakage(["some_made_up_column"])


def test_check_freshness_fresh_and_stale(valid_df):
    last_ts = valid_df["timestamp"].max().to_pydatetime()
    fresh = check_freshness(valid_df, max_age_hours=6.0, now=last_ts + timedelta(hours=2))
    assert fresh.is_fresh is True
    assert fresh.age_hours == pytest.approx(2.0)

    stale = check_freshness(valid_df, max_age_hours=6.0, now=last_ts + timedelta(hours=12))
    assert stale.is_fresh is False
    assert stale.age_hours == pytest.approx(12.0)
