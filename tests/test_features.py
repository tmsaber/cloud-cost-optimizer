"""
Tests for src/features/build_features.py and src/models/xgboost_model.py.
Run with: pytest tests/test_features.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest

from src.features.build_features import (
    FEATURE_COLUMNS,
    MAX_LOOKBACK,
    build_forecast_features,
    build_training_dataset,
)
from src.models.xgboost_model import forecast_xgboost, train_xgboost


@pytest.fixture
def synthetic_cpu_series():
    idx = pd.date_range("2026-08-01", periods=240, freq="h", tz="UTC")
    vals = 50.0 + 15.0 * np.sin(2 * np.pi * idx.hour / 24.0)
    return pd.Series(vals, index=idx, name="cpu_avg")


def test_training_dataset_has_no_future_leakage(synthetic_cpu_series):
    ds_orig = build_training_dataset(synthetic_cpu_series, horizon=24)
    assert not ds_orig.empty
    assert set(FEATURE_COLUMNS).issubset(ds_orig.columns)
    assert ds_orig["horizon_step"].between(1, 24).all()

    # Corrupt the last 24 values; features for earlier origins must remain identical.
    corrupted = synthetic_cpu_series.copy()
    corrupted.iloc[-24:] = 99.0
    ds_corrupted = build_training_dataset(corrupted, horizon=24)

    cutoff_origin = synthetic_cpu_series.index[-25]
    orig_early = ds_orig[ds_orig["origin_timestamp"] < cutoff_origin][FEATURE_COLUMNS]
    corr_early = ds_corrupted[ds_corrupted["origin_timestamp"] < cutoff_origin][FEATURE_COLUMNS]
    pd.testing.assert_frame_equal(orig_early.reset_index(drop=True), corr_early.reset_index(drop=True))


def test_build_forecast_features_shape_and_timestamps(synthetic_cpu_series):
    fc = build_forecast_features(synthetic_cpu_series, horizon=24)
    assert len(fc) == 24
    assert list(fc["horizon_step"]) == list(range(1, 25))
    assert fc["target_timestamp"].iloc[0] == synthetic_cpu_series.index[-1] + pd.Timedelta(hours=1)
    assert set(FEATURE_COLUMNS).issubset(fc.columns)


def test_train_and_forecast_xgboost(synthetic_cpu_series):
    model = train_xgboost(
        synthetic_cpu_series,
        horizon=24,
        params={"n_estimators": 20, "max_depth": 3, "random_state": 42},
    )
    preds = forecast_xgboost(model, synthetic_cpu_series, horizon=24)
    assert len(preds) == 24
    assert preds.between(0, 100).all()


def test_train_xgboost_raises_on_short_series():
    idx = pd.date_range("2026-08-01", periods=MAX_LOOKBACK, freq="h", tz="UTC")
    short = pd.Series(50.0, index=idx)
    with pytest.raises(ValueError, match="Not enough data"):
        train_xgboost(short, horizon=24)
