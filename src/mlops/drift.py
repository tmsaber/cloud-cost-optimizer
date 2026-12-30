"""
drift.py

Statistical data, covariate, and prediction-residual drift detection using:
  - Kolmogorov-Smirnov (KS) two-sample test on recent vs. baseline windows
  - Population Stability Index (PSI) with quantile binning on the baseline window
  - Backfilled target residual monitoring (rolling MAE and systematic signed bias)

No paid external services required. Used by `daily_pipeline.py` and the Streamlit
dashboard's MLOps Lifecycle tab.

CLI usage:
    python -m src.mlops.drift --csv data/processed/cloud_metrics_hourly.csv
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass(frozen=True)
class DriftConfig:
    recent_hours: int = 168
    min_reference_hours: int = 168
    n_bins: int = 10
    psi_warning_threshold: float = 0.10
    psi_drift_threshold: float = 0.25
    ks_stat_threshold: float = 0.20
    ks_pvalue_threshold: float = 0.01
    mae_drift_threshold: float = 8.0
    bias_drift_threshold: float = 5.0
    min_evaluated_rows: int = 12


@dataclass(frozen=True)
class SeriesDriftMetrics:
    column: str
    reference_count: int
    recent_count: int
    reference_mean: float
    recent_mean: float
    ks_stat: float
    ks_pvalue: float
    psi: float
    ks_drift: bool
    psi_level: str  # "stable" | "warning" | "drift"


@dataclass
class DriftReport:
    status: str  # "healthy" | "warning" | "drift_detected" | "insufficient_data"
    drift_detected: bool
    trigger_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    cpu_drift: SeriesDriftMetrics | None = None
    spot_drift: SeriesDriftMetrics | None = None
    evaluated_rows: int = 0
    rolling_mae: float | None = None
    rolling_bias: float | None = None
    rolling_mape: float | None = None
    checked_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary_text(self) -> str:
        cpu_part = (
            f"CPU KS={self.cpu_drift.ks_stat:.3f} (p={self.cpu_drift.ks_pvalue:.4f}), "
            f"PSI={self.cpu_drift.psi:.3f} [{self.cpu_drift.psi_level}]"
            if self.cpu_drift is not None
            else "CPU KS/PSI=insufficient_data"
        )
        spot_part = (
            f"Spot KS={self.spot_drift.ks_stat:.3f} (p={self.spot_drift.ks_pvalue:.4f}), "
            f"PSI={self.spot_drift.psi:.3f}"
            if self.spot_drift is not None
            else "Spot=N/A"
        )
        res_part = (
            f"Residuals(n={self.evaluated_rows}): MAE={self.rolling_mae:.3f}, Bias={self.rolling_bias:+.3f}"
            if self.rolling_mae is not None and self.rolling_bias is not None
            else "Residuals=N/A"
        )
        return f"Drift [{self.status}] | {cpu_part} | {spot_part} | {res_part}"


def _clean_array(values: np.ndarray | pd.Series) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


def compute_psi(
    reference: np.ndarray | pd.Series,
    current: np.ndarray | pd.Series,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Computes quantile-binned Population Stability Index between reference and current arrays."""
    ref = _clean_array(reference)
    cur = _clean_array(current)
    if len(ref) < 2 or len(cur) < 2:
        raise ValueError("PSI requires at least 2 finite observations in both reference and current windows.")

    if np.all(ref == ref[0]):
        return 0.0 if np.all(cur == ref[0]) else 1.0

    quantiles = np.quantile(ref, np.linspace(0.0, 1.0, max(2, n_bins) + 1))
    edges = np.unique(quantiles)
    if len(edges) < 3:
        # Low-cardinality / step distribution fallback to equal-width range around data
        lo = float(min(ref.min(), cur.min()))
        hi = float(max(ref.max(), cur.max()))
        if lo == hi:
            return 0.0
        edges = np.linspace(lo, hi, max(2, n_bins) + 1)
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = np.clip(ref_counts / len(ref), eps, None)
    cur_pct = np.clip(cur_counts / len(cur), eps, None)
    ref_pct = ref_pct / ref_pct.sum()
    cur_pct = cur_pct / cur_pct.sum()

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(max(0.0, psi), 4)


def compute_ks(
    reference: np.ndarray | pd.Series,
    current: np.ndarray | pd.Series,
) -> tuple[float, float]:
    """Computes two-sample Kolmogorov-Smirnov statistic and p-value."""
    ref = _clean_array(reference)
    cur = _clean_array(current)
    if len(ref) < 2 or len(cur) < 2:
        raise ValueError("KS test requires at least 2 finite observations in both windows.")
    res = ks_2samp(ref, cur)
    return round(float(res.statistic), 4), round(float(res.pvalue), 6)


def _evaluate_series_window(
    series: pd.Series,
    column: str,
    cfg: DriftConfig,
) -> SeriesDriftMetrics | None:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) < cfg.recent_hours + cfg.min_reference_hours:
        return None

    recent = clean.iloc[-cfg.recent_hours :].to_numpy()
    reference = clean.iloc[: -cfg.recent_hours].to_numpy()

    ks_stat, ks_pvalue = compute_ks(reference, recent)
    psi = compute_psi(reference, recent, n_bins=cfg.n_bins)

    ks_drift = (ks_stat >= cfg.ks_stat_threshold) and (ks_pvalue <= cfg.ks_pvalue_threshold)
    if psi >= cfg.psi_drift_threshold:
        psi_level = "drift"
    elif psi >= cfg.psi_warning_threshold:
        psi_level = "warning"
    else:
        psi_level = "stable"

    return SeriesDriftMetrics(
        column=column,
        reference_count=int(len(reference)),
        recent_count=int(len(recent)),
        reference_mean=round(float(np.mean(reference)), 4),
        recent_mean=round(float(np.mean(recent)), 4),
        ks_stat=ks_stat,
        ks_pvalue=ks_pvalue,
        psi=psi,
        ks_drift=ks_drift,
        psi_level=psi_level,
    )


def compute_residual_drift(
    predictions_dir: Path | str | None,
) -> dict[str, Any]:
    """Aggregates rolling MAE, signed residual bias, and MAPE across backfilled forecast CSVs."""
    if predictions_dir is None:
        return {"evaluated_rows": 0, "rolling_mae": None, "rolling_bias": None, "rolling_mape": None}
    pred_dir = Path(predictions_dir)
    if not pred_dir.exists():
        return {"evaluated_rows": 0, "rolling_mae": None, "rolling_bias": None, "rolling_mape": None}

    frames: list[pd.DataFrame] = []
    for pred_file in sorted(pred_dir.glob("forecast_*.csv")):
        try:
            df = pd.read_csv(pred_file)
        except Exception:
            continue
        if {"actual_value", "predicted_value"}.issubset(df.columns):
            sub = df[["actual_value", "predicted_value"]].dropna()
            if not sub.empty:
                frames.append(sub)

    if not frames:
        return {"evaluated_rows": 0, "rolling_mae": None, "rolling_bias": None, "rolling_mape": None}

    combined = pd.concat(frames, ignore_index=True)
    actual = combined["actual_value"].astype(float)
    pred = combined["predicted_value"].astype(float)
    err = actual - pred
    abs_err = err.abs()
    nonzero = actual != 0
    mape = float((abs_err[nonzero] / actual[nonzero].abs()).mean() * 100.0) if nonzero.any() else None

    return {
        "evaluated_rows": int(len(combined)),
        "rolling_mae": round(float(abs_err.mean()), 4),
        "rolling_bias": round(float(err.mean()), 4),
        "rolling_mape": round(mape, 4) if mape is not None else None,
    }


def evaluate_drift(
    history: pd.DataFrame,
    predictions_dir: Path | str | None = None,
    config: DriftConfig | None = None,
) -> DriftReport:
    """
    Runs end-to-end statistical drift analysis on `history` and backfilled `predictions_dir`.

    Retraining triggers when any of the following hold:
      - `cpu_avg` PSI >= `psi_drift_threshold` (default 0.25)
      - `cpu_avg` KS stat >= `ks_stat_threshold` AND p-value <= `ks_pvalue_threshold`
      - Backfilled rolling MAE > `mae_drift_threshold` (default 8.0)
      - Backfilled residual |bias| >= `bias_drift_threshold` with >= `min_evaluated_rows`
    """
    cfg = config or DriftConfig()
    ordered = history.copy()
    if "timestamp" in ordered.columns:
        ordered["timestamp"] = pd.to_datetime(ordered["timestamp"], utc=True)
        ordered = ordered.sort_values("timestamp")

    cpu_metrics = _evaluate_series_window(ordered["cpu_avg"], "cpu_avg", cfg) if "cpu_avg" in ordered.columns else None
    spot_metrics = (
        _evaluate_series_window(ordered["spot_price_avg"], "spot_price_avg", cfg)
        if "spot_price_avg" in ordered.columns
        else None
    )
    res_stats = compute_residual_drift(predictions_dir)

    reasons: list[str] = []
    warnings: list[str] = []

    if cpu_metrics is not None:
        if cpu_metrics.psi_level == "drift":
            reasons.append(f"cpu_psi={cpu_metrics.psi:.3f}>={cfg.psi_drift_threshold:.2f}")
        elif cpu_metrics.psi_level == "warning":
            warnings.append(f"Moderate CPU PSI shift ({cpu_metrics.psi:.3f} >= {cfg.psi_warning_threshold:.2f}).")

        if cpu_metrics.ks_drift:
            reasons.append(f"cpu_ks={cpu_metrics.ks_stat:.3f}(p={cpu_metrics.ks_pvalue:.4f})")

    if spot_metrics is not None:
        if spot_metrics.psi_level == "drift" or spot_metrics.ks_drift:
            warnings.append(
                f"Spot price distribution shifted (PSI={spot_metrics.psi:.3f}, KS={spot_metrics.ks_stat:.3f})."
            )

    if res_stats["rolling_mae"] is not None and res_stats["rolling_mae"] > cfg.mae_drift_threshold:
        reasons.append(f"rolling_mae={res_stats['rolling_mae']:.3f}>{cfg.mae_drift_threshold:.2f}")

    if (
        res_stats["rolling_bias"] is not None
        and res_stats["evaluated_rows"] >= cfg.min_evaluated_rows
        and abs(res_stats["rolling_bias"]) >= cfg.bias_drift_threshold
    ):
        reasons.append(
            f"rolling_bias={res_stats['rolling_bias']:+.3f}(|bias|>={cfg.bias_drift_threshold:.2f})"
        )

    if cpu_metrics is None and res_stats["evaluated_rows"] == 0:
        status = "insufficient_data"
    elif reasons:
        status = "drift_detected"
    elif warnings:
        status = "warning"
    else:
        status = "healthy"

    return DriftReport(
        status=status,
        drift_detected=bool(reasons),
        trigger_reasons=reasons,
        warnings=warnings,
        cpu_drift=cpu_metrics,
        spot_drift=spot_metrics,
        evaluated_rows=res_stats["evaluated_rows"],
        rolling_mae=res_stats["rolling_mae"],
        rolling_bias=res_stats["rolling_bias"],
        rolling_mape=res_stats["rolling_mape"],
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Statistical KS/PSI & residual drift check.")
    p.add_argument(
        "--csv",
        type=Path,
        default=REPO_ROOT / "data" / "processed" / "cloud_metrics_hourly.csv",
    )
    p.add_argument(
        "--predictions-dir",
        type=Path,
        default=REPO_ROOT / "data" / "predictions",
    )
    p.add_argument("--recent-hours", type=int, default=168)
    p.add_argument("--psi-threshold", type=float, default=0.25)
    p.add_argument("--ks-threshold", type=float, default=0.20)
    p.add_argument("--mae-threshold", type=float, default=8.0)
    p.add_argument("--json", action="store_true", help="Emit structured JSON report.")
    args = p.parse_args(argv)

    df = pd.read_csv(args.csv, parse_dates=["timestamp"])
    cfg = DriftConfig(
        recent_hours=args.recent_hours,
        psi_drift_threshold=args.psi_threshold,
        ks_stat_threshold=args.ks_threshold,
        mae_drift_threshold=args.mae_threshold,
    )
    report = evaluate_drift(df, predictions_dir=args.predictions_dir, config=cfg)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.summary_text())
        if report.trigger_reasons:
            print("Triggers:", "; ".join(report.trigger_reasons))
        if report.warnings:
            print("Warnings:", "; ".join(report.warnings))
    return 0


if __name__ == "__main__":
    sys.exit(main())
