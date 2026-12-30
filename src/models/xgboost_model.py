"""
xgboost_model.py

Level 2 challenger model. Uses the origin-relative, leakage-safe features
from src/features/build_features.py, trained as a single direct
multi-horizon model (one model predicts all 24 horizon steps, with
`horizon_step` as an explicit feature -- see that module's docstring for
why this design was chosen over naive per-target lags).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

from src.features.build_features import (
    build_training_dataset, build_forecast_features, FEATURE_COLUMNS
)

DEFAULT_PARAMS = dict(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    objective="reg:squarederror",
)


def train_xgboost(y: pd.Series, horizon: int = 24, params: dict | None = None) -> xgb.XGBRegressor:
    """Trains on every valid origin within `y` (see build_training_dataset)."""
    train_ds = build_training_dataset(y, horizon=horizon)
    if train_ds.empty:
        raise ValueError(
            f"Not enough data to build any training origin (need >= "
            f"MAX_LOOKBACK + horizon = {168 + horizon} hours, got {len(y)})."
        )

    model = xgb.XGBRegressor(**(params or DEFAULT_PARAMS))
    model.fit(train_ds[FEATURE_COLUMNS], train_ds["target"])
    return model


def forecast_xgboost(model: xgb.XGBRegressor, y: pd.Series, horizon: int = 24) -> pd.Series:
    """Forecasts the next `horizon` hours after the end of `y`."""
    fc_feats = build_forecast_features(y, horizon=horizon)
    preds = model.predict(fc_feats[FEATURE_COLUMNS])
    preds = np.clip(preds, 0, 100)  # CPU% can't go outside [0, 100]
    return pd.Series(preds, index=pd.DatetimeIndex(fc_feats["target_timestamp"]))
