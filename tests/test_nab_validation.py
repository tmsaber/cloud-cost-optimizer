"""
Offline tests for src/data/nab_loader.py and src/pipeline/nab_validation.py.
Run with: pytest tests/test_nab_validation.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest

from src.data.contract import validate_contract
from src.data.nab_loader import NAB_DATASETS, nab_to_hourly_contract_df
from src.pipeline.nab_validation import evaluate_nab_trace


def _make_5min_nab_df(hours: int = 360) -> pd.DataFrame:
    idx = pd.date_range("2026-06-01", periods=hours * 12, freq="5min", tz="UTC")
    rng = np.random.default_rng(42)
    vals = 45.0 + 15.0 * np.sin(2 * np.pi * idx.hour / 24.0) + rng.normal(0, 2.0, len(idx))
    return pd.DataFrame({"timestamp": idx, "value": np.clip(vals, 0.0, 100.0)})


def test_nab_registry_contains_curated_suite():
    assert {"ec2_5f5533", "grok_asg", "asg_misconfig"}.issubset(NAB_DATASETS.keys())


def test_nab_to_hourly_contract_df_resamples_and_passes_contract():
    raw_5min = _make_5min_nab_df(hours=72)
    # Drop a 30-min block to verify time interpolation repairs small gaps
    raw_with_gap = raw_5min.drop(index=range(100, 106)).reset_index(drop=True)

    hourly = nab_to_hourly_contract_df(raw_with_gap)
    assert len(hourly) == 72
    assert (hourly["cpu_max"] >= hourly["cpu_avg"]).all()

    result = validate_contract(hourly)
    assert result.passed, result.report()


def test_evaluate_nab_trace_end_to_end():
    raw_5min = _make_5min_nab_df(hours=360)
    hourly = nab_to_hourly_contract_df(raw_5min)

    res = evaluate_nab_trace(
        hourly,
        dataset_key="synthetic_nab",
        anomaly_timestamps=("2026-06-14 12:00:00",),
        n_folds=1,
        sarimax_maxiter=25,
        xgb_params={"n_estimators": 10, "max_depth": 3, "random_state": 42},
    )
    assert res.hours_total == 360
    assert res.n_folds == 1
    assert res.sarimax_cv_mae >= 0
    assert res.xgb_cv_mae >= 0
    assert 0.0 <= res.sarimax_cv_ci_coverage_pct <= 100.0
    assert res.cv_promotion_verdict in {"KEEP SARIMAX", "PROMOTE XGBoost"}
    assert res.savings_lower_usd >= res.savings_point_usd >= 0
    assert res.anomaly_hours_in_eval > 0
    assert res.anomaly_sarimax_mae is not None
