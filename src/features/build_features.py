"""
build_features.py

Feature engineering for the XGBoost challenger model (Level 2), built to
be leakage-safe under this project's actual forecasting setup: a 24-hour
BLOCK forecast (predict the whole next day at once from one origin point),
not 1-step-ahead.

--------------------------------------------------------------------------
WHY THIS DOESN'T USE THE MASTER PROMPT'S LAG LIST LITERALLY
--------------------------------------------------------------------------
A naive lag_1 feature ("the actual value 1 hour before the target
timestamp") is only knowable for the FIRST hour of a 24h-ahead forecast.
For hour 14 of tomorrow, "1 hour before" is hour 13 of tomorrow -- which
hasn't happened yet at forecast time. Using it anyway means either (a)
silently leaking the true future value during backtesting (looks great,
is fraudulent), or (b) recursively feeding in the model's OWN prior
predictions as if they were lags (valid, but compounds error and is a
different, more complex model design than what's built here).

This module uses the DIRECT MULTI-HORIZON strategy instead: every feature
is computed relative to the FORECAST ORIGIN (the last real observation
before the 24h forecast window starts), and an explicit `horizon_step`
(1-24) feature tells the model how far into the forecast each row is.
This is leakage-free by construction -- every feature for every one of
the 24 target hours is only ever built from data at-or-before the origin.

One trained model handles all 24 horizon steps (not 24 separate models),
keeping this at a comparable complexity to the SARIMAX baseline it's
being compared against.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Lags computed relative to the ORIGIN (not the target timestamp).
# All of these require only data at-or-before the origin -- safe for
# every one of the 24 horizon steps.
ORIGIN_LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 168]
ROLLING_WINDOWS = [3, 6, 12, 24]
MAX_LOOKBACK = max(ORIGIN_LAGS + [max(ROLLING_WINDOWS) + 1])  # how much history an origin needs behind it


def _origin_features(y: pd.Series, origin_pos: int) -> dict:
    """
    Computes all origin-relative features for a single origin position
    (an integer index into `y`). `origin_pos` is the LAST position
    included in history -- i.e. the forecast starts at origin_pos + 1.
    """
    feats = {}
    for lag in ORIGIN_LAGS:
        feats[f"origin_lag_{lag}"] = y.iloc[origin_pos - lag + 1]

    window_vals = y.iloc[max(0, origin_pos - max(ROLLING_WINDOWS) + 1): origin_pos + 1]
    for w in ROLLING_WINDOWS:
        feats[f"origin_rolling_mean_{w}"] = y.iloc[origin_pos - w + 1: origin_pos + 1].mean()
    feats["origin_rolling_std_24"] = y.iloc[origin_pos - 24 + 1: origin_pos + 1].std()

    return feats


def build_training_dataset(y: pd.Series, horizon: int = 24) -> pd.DataFrame:
    """
    Builds one row per (origin, horizon_step) pair across all valid
    origins in `y` -- i.e. every origin that has enough history behind it
    (>= MAX_LOOKBACK) and enough future target values ahead of it
    (>= horizon). Each row's features are entirely origin-relative;
    `target` is the actual value at that horizon step; calendar features
    are for the TARGET timestamp (always knowable in advance -- see
    src/data/contract.py, hour_of_day/day_of_week/is_weekend/month are
    all KNOWN_AT_FORECAST_TIME).
    """
    rows = []
    n = len(y)
    first_valid_origin = MAX_LOOKBACK - 1
    last_valid_origin = n - horizon - 1

    for origin_pos in range(first_valid_origin, last_valid_origin + 1):
        origin_feats = _origin_features(y, origin_pos)
        origin_ts = y.index[origin_pos]

        for h in range(1, horizon + 1):
            target_pos = origin_pos + h
            target_ts = y.index[target_pos]
            row = dict(origin_feats)
            row["horizon_step"] = h
            row["hour_of_day"] = target_ts.hour
            row["day_of_week"] = target_ts.dayofweek
            row["is_weekend"] = int(target_ts.dayofweek >= 5)
            row["month"] = target_ts.month
            row["origin_timestamp"] = origin_ts
            row["target_timestamp"] = target_ts
            row["target"] = y.iloc[target_pos]
            rows.append(row)

    return pd.DataFrame(rows)


def build_forecast_features(y: pd.Series, horizon: int = 24) -> pd.DataFrame:
    """
    Builds the 24 feature rows needed to forecast the NEXT `horizon`
    hours after the end of `y` (no target column -- this is for
    prediction, not training).
    """
    origin_pos = len(y) - 1
    origin_feats = _origin_features(y, origin_pos)
    origin_ts = y.index[origin_pos]

    rows = []
    for h in range(1, horizon + 1):
        target_ts = origin_ts + pd.Timedelta(hours=h)
        row = dict(origin_feats)
        row["horizon_step"] = h
        row["hour_of_day"] = target_ts.hour
        row["day_of_week"] = target_ts.dayofweek
        row["is_weekend"] = int(target_ts.dayofweek >= 5)
        row["month"] = target_ts.month
        row["target_timestamp"] = target_ts
        rows.append(row)

    return pd.DataFrame(rows)


FEATURE_COLUMNS = (
    [f"origin_lag_{lag}" for lag in ORIGIN_LAGS]
    + [f"origin_rolling_mean_{w}" for w in ROLLING_WINDOWS]
    + ["origin_rolling_std_24", "horizon_step", "hour_of_day", "day_of_week", "is_weekend", "month"]
)
