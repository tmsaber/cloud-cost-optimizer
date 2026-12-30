"""
Tests for src/models/champion_challenger.py.
Run with: pytest tests/test_champion_challenger.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from src.models.champion_challenger import evaluate_promotion


def test_promotes_when_improvement_exceeds_threshold():
    res = evaluate_promotion(champion_mae=10.0, challenger_mae=9.5, threshold_pct=3.0)
    assert res.promote is True
    assert res.improvement_pct == pytest.approx(5.0)
    assert "PROMOTE challenger" in res.report()


def test_promotes_on_exact_threshold():
    res = evaluate_promotion(champion_mae=10.0, challenger_mae=9.7, threshold_pct=3.0)
    assert res.promote is True
    assert res.improvement_pct == pytest.approx(3.0)


def test_rejects_small_improvement_below_threshold():
    res = evaluate_promotion(champion_mae=10.0, challenger_mae=9.8, threshold_pct=3.0)
    assert res.promote is False
    assert "KEEP champion" in res.report()


def test_rejects_regression():
    res = evaluate_promotion(champion_mae=3.097, challenger_mae=3.325, threshold_pct=3.0)
    assert res.promote is False
    assert res.improvement_pct < 0
    assert "regression" in res.report()
