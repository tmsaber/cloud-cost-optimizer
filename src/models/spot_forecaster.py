"""
spot_forecaster.py

Leakage-free direct multi-horizon Spot price & spike-risk forecaster (`p50` and `p95`)
using native XGBoost quantile regression (`objective="reg:quantileerror"`), validated via
chronological walk-forward CV against the trailing 168h quantile baseline.

If history is too short or the walk-forward CV MAE of the quantile `p50` model does
not strictly beat the trailing median baseline, it cleanly falls back to the trailing
`(median, p95)` estimator and records `method="trailing_quantile_fallback"`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

SPOT_LAGS = (1, 2, 3, 6, 12, 24, 48)
SPOT_MAX_LOOKBACK = max(SPOT_LAGS)
SPOT_FEATURE_COLUMNS = [
    "spot_lag_1",
    "spot_lag_2",
    "spot_lag_3",
    "spot_lag_6",
    "spot_lag_12",
    "spot_lag_24",
    "spot_lag_48",
    "spot_rolling_mean_6",
    "spot_rolling_mean_24",
    "spot_rolling_std_24",
    "spot_rolling_max_24",
    "spot_origin_spread",
    "horizon_step",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
]

DEFAULT_SPOT_XGB_PARAMS: dict[str, Any] = {
    "n_estimators": 80,
    "max_depth": 3,
    "learning_rate": 0.06,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "random_state": 42,
    "n_jobs": 1,
}


@dataclass(frozen=True)
class SpotForecastResult:
    future_index: pd.DatetimeIndex
    p50: pd.Series
    p95: pd.Series
    method: str  # "xgboost_quantile" | "trailing_quantile_fallback"
    cv_mae_model: float | None = None
    cv_mae_baseline: float | None = None
    cv_p95_coverage: float | None = None
    validated_better_than_baseline: bool = False


def _normalize_spot_df(spot_history: pd.DataFrame | pd.Series) -> pd.DataFrame:
    if isinstance(spot_history, pd.Series):
        df = pd.DataFrame(
            {
                "spot_price_avg": spot_history.astype(float),
                "spot_price_max": spot_history.astype(float),
            },
            index=pd.DatetimeIndex(spot_history.index),
        )
    else:
        df = spot_history.copy()
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.set_index("timestamp")
        df.index = pd.DatetimeIndex(pd.to_datetime(df.index, utc=True))
        if "spot_price_max" not in df.columns:
            df["spot_price_max"] = df["spot_price_avg"]
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df.index.freq = "h"
    return df[["spot_price_avg", "spot_price_max"]].astype(float)


def _origin_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized origin-only Spot features computed strictly up to origin `t`."""
    avg = df["spot_price_avg"].astype(float)
    max_s = df["spot_price_max"].astype(float)
    feats: dict[str, pd.Series] = {f"spot_lag_{lag}": avg.shift(lag - 1) for lag in SPOT_LAGS}
    feats["spot_rolling_mean_6"] = avg.rolling(6, min_periods=6).mean()
    feats["spot_rolling_mean_24"] = avg.rolling(24, min_periods=24).mean()
    feats["spot_rolling_std_24"] = avg.rolling(24, min_periods=24).std(ddof=0)
    feats["spot_rolling_max_24"] = avg.rolling(24, min_periods=24).max()
    feats["spot_origin_spread"] = (max_s - avg).clip(lower=0.0)
    return pd.DataFrame(feats, index=df.index)


def build_spot_training_table(
    df: pd.DataFrame,
    horizon: int = 24,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Constructs leakage-free origin-relative supervised rows for Spot `p50` (`spot_price_avg`)
    and spike `p95` (`spot_price_max`) across forecast steps `1..horizon`.
    """
    origin_df = _origin_feature_frame(df)
    avg = df["spot_price_avg"].astype(float)
    max_s = df["spot_price_max"].astype(float)
    ts_idx = df.index
    valid_slice = slice(SPOT_MAX_LOOKBACK - 1, len(df) - horizon)
    base_origins = origin_df.iloc[valid_slice]

    frames: list[pd.DataFrame] = []
    targets_avg: list[np.ndarray] = []
    targets_max: list[np.ndarray] = []

    for h in range(1, horizon + 1):
        target_ts = ts_idx[SPOT_MAX_LOOKBACK - 1 + h : len(df) - horizon + h]
        block = base_origins.copy()
        block["horizon_step"] = float(h)
        block["hour_of_day"] = target_ts.hour.astype(float)
        block["day_of_week"] = target_ts.dayofweek.astype(float)
        block["is_weekend"] = (target_ts.dayofweek >= 5).astype(float)
        frames.append(block)
        targets_avg.append(avg.iloc[SPOT_MAX_LOOKBACK - 1 + h : len(df) - horizon + h].to_numpy())
        targets_max.append(max_s.iloc[SPOT_MAX_LOOKBACK - 1 + h : len(df) - horizon + h].to_numpy())

    X = pd.concat(frames, ignore_index=True)[SPOT_FEATURE_COLUMNS]
    y_avg = pd.Series(np.concatenate(targets_avg), dtype=float)
    y_max = pd.Series(np.concatenate(targets_max), dtype=float)
    return X, y_avg, y_max


def build_spot_forecast_features(df: pd.DataFrame, horizon: int = 24) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    if len(df) < SPOT_MAX_LOOKBACK:
        raise ValueError(f"Need at least {SPOT_MAX_LOOKBACK} hours of Spot history, got {len(df)}.")
    snap = _origin_feature_frame(df).iloc[-1].to_dict()
    last_ts = df.index[-1]
    future_index = pd.date_range(last_ts + pd.Timedelta(hours=1), periods=horizon, freq="h", tz=last_ts.tz)
    rows = []
    for h, ts in enumerate(future_index, start=1):
        rows.append(
            {
                **snap,
                "horizon_step": float(h),
                "hour_of_day": float(ts.hour),
                "day_of_week": float(ts.dayofweek),
                "is_weekend": float(int(ts.dayofweek >= 5)),
            }
        )
    return pd.DataFrame(rows, columns=SPOT_FEATURE_COLUMNS, index=future_index), future_index


def _fit_quantile_pair(
    X: pd.DataFrame,
    y_avg: pd.Series,
    y_max: pd.Series,
    params: dict[str, Any] | None = None,
) -> tuple[XGBRegressor, XGBRegressor]:
    cfg = {**DEFAULT_SPOT_XGB_PARAMS, **(params or {})}
    m_p50 = XGBRegressor(objective="reg:quantileerror", quantile_alpha=0.50, **cfg)
    m_p95 = XGBRegressor(objective="reg:quantileerror", quantile_alpha=0.95, **cfg)
    m_p50.fit(X, y_avg)
    m_p95.fit(X, y_max)
    return m_p50, m_p95


def forecast_spot_prices(
    spot_history: pd.DataFrame | pd.Series,
    horizon: int = 24,
    n_folds: int = 3,
    lookback_hours: int = 168,
    xgb_params: dict[str, Any] | None = None,
) -> SpotForecastResult:
    """
    Produces 24h Spot `(p50, p95)` forecasts with walk-forward CV validation against
    the trailing 168h `(median, p95)` baseline. Falls back cleanly whenever history
    is insufficient or CV MAE does not strictly improve over the baseline.
    """
    df = _normalize_spot_df(spot_history)
    last_ts = df.index[-1]
    future_index = pd.date_range(last_ts + pd.Timedelta(hours=1), periods=horizon, freq="h", tz=last_ts.tz)

    tail = df.iloc[-min(len(df), lookback_hours) :]
    base_p50 = float(max(1e-5, tail["spot_price_avg"].median()))
    base_p95 = float(max(base_p50, tail["spot_price_max"].quantile(0.95)))
    fallback_p50 = pd.Series(np.full(horizon, round(base_p50, 5)), index=future_index, dtype=float)
    fallback_p95 = pd.Series(np.full(horizon, round(base_p95, 5)), index=future_index, dtype=float)

    min_required = SPOT_MAX_LOOKBACK + horizon * (n_folds + 1)
    if len(df) < min_required or float(df["spot_price_avg"].std(ddof=0)) == 0.0:
        return SpotForecastResult(
            future_index=future_index,
            p50=fallback_p50,
            p95=fallback_p95,
            method="trailing_quantile_fallback",
        )

    max_folds = max(1, (len(df) - (SPOT_MAX_LOOKBACK + horizon)) // horizon)
    actual_folds = min(n_folds, max_folds)
    fold_ends = [len(df) - horizon * (actual_folds - 1 - i) for i in range(actual_folds)]

    model_maes: list[float] = []
    baseline_maes: list[float] = []
    coverages: list[float] = []

    try:
        for val_end in fold_ends:
            val_start = val_end - horizon
            tr_df = df.iloc[:val_start]
            va_df = df.iloc[val_start:val_end]

            X_tr, y_tr_avg, y_tr_max = build_spot_training_table(tr_df, horizon=horizon)
            if X_tr.empty:
                return SpotForecastResult(
                    future_index=future_index,
                    p50=fallback_p50,
                    p95=fallback_p95,
                    method="trailing_quantile_fallback",
                )
            X_va, _ = build_spot_forecast_features(tr_df, horizon=horizon)

            m_p50, m_p95 = _fit_quantile_pair(X_tr, y_tr_avg, y_tr_max, params=xgb_params)
            va_p50 = np.clip(m_p50.predict(X_va), 1e-5, None)
            va_p95 = np.maximum(np.clip(m_p95.predict(X_va), 1e-5, None), va_p50)

            fold_tail = tr_df.iloc[-min(len(tr_df), lookback_hours) :]
            fold_base_p50 = float(max(1e-5, fold_tail["spot_price_avg"].median()))

            model_maes.append(float(mean_absolute_error(va_df["spot_price_avg"].values, va_p50)))
            baseline_maes.append(
                float(mean_absolute_error(va_df["spot_price_avg"].values, np.full(horizon, fold_base_p50)))
            )
            coverages.append(float(np.mean(va_df["spot_price_max"].values <= va_p95)))

        cv_model_mae = round(float(np.mean(model_maes)), 6)
        cv_base_mae = round(float(np.mean(baseline_maes)), 6)
        cv_cov = round(float(np.mean(coverages)), 4)

        if cv_model_mae >= cv_base_mae:
            return SpotForecastResult(
                future_index=future_index,
                p50=fallback_p50,
                p95=fallback_p95,
                method="trailing_quantile_fallback",
                cv_mae_model=cv_model_mae,
                cv_mae_baseline=cv_base_mae,
                cv_p95_coverage=cv_cov,
                validated_better_than_baseline=False,
            )

        X_full, y_full_avg, y_full_max = build_spot_training_table(df, horizon=horizon)
        X_fut, fut_idx = build_spot_forecast_features(df, horizon=horizon)
        full_p50, full_p95 = _fit_quantile_pair(X_full, y_full_avg, y_full_max, params=xgb_params)

        pred_p50 = np.clip(full_p50.predict(X_fut), 1e-5, None)
        pred_p95 = np.maximum(np.clip(full_p95.predict(X_fut), 1e-5, None), pred_p50)
        if not (np.all(np.isfinite(pred_p50)) and np.all(np.isfinite(pred_p95))):
            raise ValueError("Non-finite Spot quantile predictions.")

        return SpotForecastResult(
            future_index=fut_idx,
            p50=pd.Series(np.round(pred_p50, 5), index=fut_idx, dtype=float),
            p95=pd.Series(np.round(pred_p95, 5), index=fut_idx, dtype=float),
            method="xgboost_quantile",
            cv_mae_model=cv_model_mae,
            cv_mae_baseline=cv_base_mae,
            cv_p95_coverage=cv_cov,
            validated_better_than_baseline=True,
        )
    except Exception:
        return SpotForecastResult(
            future_index=future_index,
            p50=fallback_p50,
            p95=fallback_p95,
            method="trailing_quantile_fallback",
        )
