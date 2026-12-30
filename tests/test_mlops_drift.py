"""
Unit and integration tests for src/mlops/drift.py (KS two-sample, PSI, and residual bias/MAE drift).
Run with: pytest tests/test_mlops_drift.py -v
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest

from src.mlops.drift import (
    DriftConfig,
    compute_ks,
    compute_psi,
    evaluate_drift,
    main as drift_main,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = REPO_ROOT / "data" / "processed" / "cloud_metrics_hourly.csv"


def _synthetic_history(hours: int = 500, shift_last_hours: int = 0, shift_delta: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    idx = pd.date_range("2026-01-01", periods=hours, freq="h", tz="UTC")
    cpu = 50.0 + 10.0 * np.sin(2.0 * np.pi * np.arange(hours) / 24.0) + rng.normal(0.0, 2.5, size=hours)
    if shift_last_hours > 0 and shift_delta != 0.0:
        cpu[-shift_last_hours:] += shift_delta
    cpu = np.clip(cpu, 0.0, 100.0)
    spot = 0.06 + rng.normal(0.0, 0.002, size=hours)
    return pd.DataFrame({"timestamp": idx, "cpu_avg": cpu, "spot_price_avg": spot})


def test_compute_psi_and_ks_distinguish_stable_vs_shifted():
    rng = np.random.default_rng(7)
    ref = rng.normal(50.0, 5.0, size=300)
    same = rng.normal(50.0, 5.0, size=168)
    shifted = rng.normal(75.0, 5.0, size=168)

    psi_same = compute_psi(ref, same)
    ks_same, p_same = compute_ks(ref, same)
    assert psi_same < 0.25
    assert p_same > 0.01

    psi_shift = compute_psi(ref, shifted)
    ks_shift, p_shift = compute_ks(ref, shifted)
    assert psi_shift >= 0.25
    assert ks_shift >= 0.20
    assert p_shift <= 0.01

    # Constant distribution edge case
    const = np.full(20, 40.0)
    assert compute_psi(const, const) == 0.0


def test_evaluate_drift_healthy_vs_shifted_and_insufficient():
    healthy_df = _synthetic_history(hours=504)
    healthy = evaluate_drift(healthy_df, config=DriftConfig(recent_hours=168, min_reference_hours=168))
    assert healthy.status == "healthy"
    assert healthy.drift_detected is False
    assert healthy.cpu_drift is not None
    assert healthy.cpu_drift.psi < 0.25

    shifted_df = _synthetic_history(hours=504, shift_last_hours=168, shift_delta=25.0)
    shifted = evaluate_drift(shifted_df, config=DriftConfig(recent_hours=168, min_reference_hours=168))
    assert shifted.status == "drift_detected"
    assert shifted.drift_detected is True
    assert any("cpu_psi" in r for r in shifted.trigger_reasons)
    assert any("cpu_ks" in r for r in shifted.trigger_reasons)

    short = evaluate_drift(healthy_df.iloc[:100])
    assert short.status == "insufficient_data"
    assert short.drift_detected is False


def test_evaluate_drift_detects_systematic_residual_bias(tmp_path):
    df = _synthetic_history(hours=504)
    pred_dir = tmp_path / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)
    # MAE=6.0 (below mae_drift_threshold=8.0), but signed bias=+6.0 >= bias_drift_threshold=5.0
    pd.DataFrame(
        {
            "target_timestamp": df["timestamp"].iloc[-20:],
            "predicted_value": np.full(20, 44.0),
            "actual_value": np.full(20, 50.0),
        }
    ).to_csv(pred_dir / "forecast_bias.csv", index=False)

    report = evaluate_drift(
        df,
        predictions_dir=pred_dir,
        config=DriftConfig(mae_drift_threshold=8.0, bias_drift_threshold=5.0, min_evaluated_rows=12),
    )
    assert report.drift_detected is True
    assert report.rolling_mae == pytest.approx(6.0)
    assert report.rolling_bias == pytest.approx(6.0)
    assert any("rolling_bias" in r for r in report.trigger_reasons)


def test_drift_on_project_dataset_and_cli_json(capsys):
    if not CSV_PATH.exists():
        pytest.skip("Sample CSV missing.")
    df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
    report = evaluate_drift(df)
    assert report.cpu_drift is not None
    # Deterministic healthy mock baseline must not trigger false CPU drift
    assert not any("cpu_psi" in r or "cpu_ks" in r for r in report.trigger_reasons)

    rc = drift_main(["--csv", str(CSV_PATH), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert "status" in payload and "cpu_drift" in payload
