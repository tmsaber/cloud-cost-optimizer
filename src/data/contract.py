"""
contract.py

Formal data contract for cloud_metrics_hourly.csv.

This turns discipline that previously lived only in docstrings and
conversation ("spot_price_avg's future value isn't known at forecast
time") into enforced, testable code. Two jobs:

  1. SCHEMA VALIDATION — the CSV has the right columns, types, frequency,
     ranges, no duplicates, no unexpected gaps.
  2. LEAKAGE CLASSIFICATION — every column is explicitly tagged as
     KNOWN_AT_FORECAST_TIME or UNKNOWN_AT_FORECAST_TIME, and a helper
     function asserts that a given exog matrix used for forecasting only
     contains columns your forecasting code is actually allowed to use.

Run this module directly (`python -m src.data.contract <csv_path>`) to
validate a CSV from the command line, or import `validate_contract()` /
`assert_no_leakage()` from a pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

import numpy as np
import pandas as pd


class Availability(Enum):
    KNOWN_AT_FORECAST_TIME = "known"
    UNKNOWN_AT_FORECAST_TIME = "unknown"


@dataclass
class ColumnSpec:
    name: str
    dtype: str  # "float", "int", "datetime"
    availability: Availability
    min_value: float | None = None
    max_value: float | None = None
    reason: str = ""


# --------------------------------------------------------------------------- #
# THE CONTRACT — one entry per column in cloud_metrics_hourly.csv.
#
# This is the single source of truth for "is this column safe to use as a
# future exog input." Any code building a future exog matrix should be
# checked against this, not re-decide it ad hoc per script.
# --------------------------------------------------------------------------- #
CONTRACT: dict[str, ColumnSpec] = {
    "timestamp": ColumnSpec(
        "timestamp", "datetime", Availability.KNOWN_AT_FORECAST_TIME,
        reason="The clock itself -- always known at any forecast time, trivially.",
    ),
    "cpu_avg": ColumnSpec(
        "cpu_avg", "float", Availability.UNKNOWN_AT_FORECAST_TIME,
        min_value=0, max_value=100,
        reason="This is the forecast TARGET. Its future value is exactly what "
               "we're trying to predict -- using it as an input would be "
               "trivial leakage (predicting cpu_avg using cpu_avg).",
    ),
    "cpu_max": ColumnSpec(
        "cpu_max", "float", Availability.UNKNOWN_AT_FORECAST_TIME,
        min_value=0, max_value=100,
        reason="Same instrument as cpu_avg, same future-unknown status. Not "
               "currently used as a model input, but flagged in case it is later.",
    ),
    "spot_price_avg": ColumnSpec(
        "spot_price_avg", "float", Availability.UNKNOWN_AT_FORECAST_TIME,
        min_value=0,
        reason="Future spot price is NOT known in advance -- that's part of "
               "what a real cost-optimization system reasons about, not a "
               "given. Currently handled via a documented PERSISTENCE "
               "assumption in cost_optimizer.build_future_exog(), not a true "
               "forecast. See that module's docstring.",
    ),
    "spot_price_max": ColumnSpec(
        "spot_price_max", "float", Availability.UNKNOWN_AT_FORECAST_TIME,
        min_value=0,
        reason="Same as spot_price_avg -- not currently used as a model input.",
    ),
    "hour_of_day": ColumnSpec(
        "hour_of_day", "int", Availability.KNOWN_AT_FORECAST_TIME,
        min_value=0, max_value=23,
        reason="Pure calendar arithmetic from the timestamp -- fully known for "
               "any future hour in advance.",
    ),
    "day_of_week": ColumnSpec(
        "day_of_week", "int", Availability.KNOWN_AT_FORECAST_TIME,
        min_value=0, max_value=6,
        reason="Pure calendar arithmetic -- fully known in advance.",
    ),
    "is_weekend": ColumnSpec(
        "is_weekend", "int", Availability.KNOWN_AT_FORECAST_TIME,
        min_value=0, max_value=1,
        reason="Derived purely from day_of_week -- fully known in advance. "
               "Currently used as a SARIMAX exog input, correctly.",
    ),
}

EXPECTED_FREQUENCY = "h"  # hourly


# --------------------------------------------------------------------------- #
# Validation result
# --------------------------------------------------------------------------- #
@dataclass
class ValidationResult:
    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def report(self) -> str:
        lines = [f"Contract validation: {'PASSED' if self.passed else 'FAILED'}"]
        if self.errors:
            lines.append(f"\n{len(self.errors)} ERROR(S):")
            lines += [f"  - {e}" for e in self.errors]
        if self.warnings:
            lines.append(f"\n{len(self.warnings)} WARNING(S):")
            lines += [f"  - {w}" for w in self.warnings]
        if not self.errors and not self.warnings:
            lines.append("No issues found.")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Core validation
# --------------------------------------------------------------------------- #
def validate_contract(df: pd.DataFrame) -> ValidationResult:
    """
    Validates a raw (not-yet-indexed) DataFrame -- i.e. straight out of
    `pd.read_csv(..., parse_dates=["timestamp"])`, BEFORE `.set_index()`.
    """
    errors: list[str] = []
    warnings: list[str] = []

    # 1. Schema: expected columns present
    expected_cols = set(CONTRACT.keys())
    actual_cols = set(df.columns)
    missing = expected_cols - actual_cols
    extra = actual_cols - expected_cols
    if missing:
        errors.append(f"Missing expected columns: {sorted(missing)}")
    if extra:
        warnings.append(
            f"Unexpected extra columns not in the contract: {sorted(extra)} -- "
            f"add a ColumnSpec entry and classify known/unknown before using them."
        )

    if "timestamp" not in df.columns:
        errors.append("Cannot continue validation without a 'timestamp' column.")
        return ValidationResult(passed=False, errors=errors, warnings=warnings)

    # 2. Timestamp dtype and timezone
    if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        errors.append("'timestamp' column is not a datetime dtype -- did you forget parse_dates=?")
    else:
        if df["timestamp"].dt.tz is None:
            warnings.append("'timestamp' has no timezone info -- expected UTC-aware timestamps.")

    # 3. Duplicate timestamps
    dup_count = df["timestamp"].duplicated().sum()
    if dup_count > 0:
        errors.append(f"{dup_count} duplicate timestamp(s) found.")

    # 4. Hourly frequency / missing timestamps (gaps)
    sorted_ts = df["timestamp"].sort_values()
    if len(sorted_ts) > 1:
        diffs = sorted_ts.diff().dropna()
        expected_delta = pd.Timedelta(hours=1)
        gap_count = (diffs != expected_delta).sum()
        if gap_count > 0:
            errors.append(
                f"{gap_count} gap(s) or irregular interval(s) in the timestamp "
                f"sequence -- expected a strict {expected_delta} step throughout."
            )

    # 5. Per-column dtype, missing values, range checks
    for col, spec in CONTRACT.items():
        if col not in df.columns:
            continue  # already flagged as missing above

        na_count = df[col].isna().sum()
        if na_count > 0:
            errors.append(f"Column '{col}' has {na_count} missing value(s).")

        if spec.dtype in ("float", "int") and col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                errors.append(f"Column '{col}' expected numeric dtype, got {df[col].dtype}.")
                continue

            if spec.min_value is not None:
                below = (df[col] < spec.min_value).sum()
                if below > 0:
                    errors.append(
                        f"Column '{col}' has {below} value(s) below the expected "
                        f"minimum ({spec.min_value})."
                    )
            if spec.max_value is not None:
                above = (df[col] > spec.max_value).sum()
                if above > 0:
                    errors.append(
                        f"Column '{col}' has {above} value(s) above the expected "
                        f"maximum ({spec.max_value})."
                    )

    passed = len(errors) == 0
    return ValidationResult(passed=passed, errors=errors, warnings=warnings)


@dataclass
class FreshnessResult:
    is_fresh: bool
    last_timestamp: pd.Timestamp
    age_hours: float
    max_age_hours: float
    message: str


def check_freshness(
    df: pd.DataFrame,
    max_age_hours: float = 6.0,
    now: datetime | None = None,
) -> FreshnessResult:
    """
    Checks that the newest timestamp in `df` is within `max_age_hours` of `now`
    (defaults to current UTC time). Supports either a `'timestamp'` column or
    a `DatetimeIndex`.
    """
    if "timestamp" in df.columns:
        ts_series = pd.to_datetime(df["timestamp"], utc=True)
        last_ts = ts_series.max()
    elif isinstance(df.index, pd.DatetimeIndex):
        idx = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
        last_ts = idx.max()
    else:
        raise ValueError("DataFrame must have a 'timestamp' column or DatetimeIndex.")

    if pd.isna(last_ts):
        raise ValueError("DataFrame contains no valid timestamps.")

    ref_now = pd.Timestamp(now if now is not None else datetime.now(timezone.utc))
    if ref_now.tzinfo is None:
        ref_now = ref_now.tz_localize("UTC")
    else:
        ref_now = ref_now.tz_convert("UTC")

    age_hours = (ref_now - last_ts).total_seconds() / 3600.0
    is_fresh = age_hours <= max_age_hours
    status = "FRESH" if is_fresh else "STALE"
    message = (
        f"Data freshness {status}: last timestamp {last_ts.isoformat()} is "
        f"{age_hours:.2f}h old (limit: {max_age_hours:.2f}h)."
    )
    return FreshnessResult(
        is_fresh=is_fresh,
        last_timestamp=last_ts,
        age_hours=age_hours,
        max_age_hours=max_age_hours,
        message=message,
    )


# --------------------------------------------------------------------------- #
# Leakage assertion -- the actual enforcement hook for pipeline code
# --------------------------------------------------------------------------- #
def assert_no_leakage(exog_columns: list[str]) -> None:
    """
    Call this wherever a future exog matrix is being assembled for
    forecasting (e.g. cost_optimizer.build_future_exog). Raises if any
    column isn't classified KNOWN_AT_FORECAST_TIME in the contract.

    This is deliberately a hard failure, not a warning -- a future exog
    matrix containing an unknown-at-forecast-time column is a leakage bug,
    not a style issue.
    """
    problems = []
    for col in exog_columns:
        if col not in CONTRACT:
            problems.append(f"'{col}' is not in the data contract at all -- "
                             f"add a ColumnSpec and classify it before using it as exog.")
            continue
        spec = CONTRACT[col]
        if spec.availability != Availability.KNOWN_AT_FORECAST_TIME:
            problems.append(
                f"'{col}' is classified UNKNOWN_AT_FORECAST_TIME "
                f"({spec.reason}) -- using it as a future exog input is a "
                f"leakage bug unless you are deliberately using a documented "
                f"approximation (e.g. persistence) and have reviewed that "
                f"tradeoff explicitly."
            )
    if problems:
        raise ValueError(
            "Leakage check failed for proposed future exog columns "
            f"{exog_columns}:\n" + "\n".join(f"  - {p}" for p in problems)
        )


def print_contract_summary() -> None:
    print("================ DATA CONTRACT ================\n")
    for col, spec in CONTRACT.items():
        print(f"{col:20s} [{spec.dtype:8s}] {spec.availability.value.upper():8s}  {spec.reason}")


# --------------------------------------------------------------------------- #
# CLI entrypoint
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python -m src.data.contract <path_to_csv>")
        sys.exit(1)

    csv_path = sys.argv[1]
    df = pd.read_csv(csv_path, parse_dates=["timestamp"])

    print_contract_summary()
    print()

    result = validate_contract(df)
    print(result.report())

    sys.exit(0 if result.passed else 1)
