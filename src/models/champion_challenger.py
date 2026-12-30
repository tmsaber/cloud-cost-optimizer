"""
champion_challenger.py

Compares a challenger model's metrics against the current champion's, and
decides whether to promote -- per the master prompt's Level 2 spec:
"challenger must improve MAE by at least N% [configurable]."

Deliberately tiny and dependency-free: this is a decision function, not a
training pipeline -- keeping it separate means it can be reused for any
future champion/challenger comparison (XGBoost vs SARIMAX today, an
ensemble vs XGBoost later) without duplicating the promotion logic.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ChampionChallengerResult:
    champion_mae: float
    challenger_mae: float
    improvement_pct: float
    threshold_pct: float
    promote: bool

    def report(self) -> str:
        verdict = "PROMOTE challenger" if self.promote else "KEEP champion"
        direction = "improvement" if self.improvement_pct >= 0 else "regression"
        return (
            f"Champion MAE:     {self.champion_mae:.3f}\n"
            f"Challenger MAE:   {self.challenger_mae:.3f}\n"
            f"Change:           {self.improvement_pct:+.2f}% ({direction})\n"
            f"Required to promote: >= {self.threshold_pct:.1f}% improvement\n"
            f"Decision:         {verdict}"
        )


def evaluate_promotion(champion_mae: float, challenger_mae: float, threshold_pct: float = 3.0) -> ChampionChallengerResult:
    """
    improvement_pct > 0 means the challenger has LOWER (better) MAE than
    the champion, by that percentage. Promotion requires the improvement
    to meet or exceed `threshold_pct` -- an exact tie or a small edge
    doesn't automatically win; per the master prompt, unnecessary
    complexity should only replace a simpler working component when the
    gain is clear.
    """
    improvement_pct = (champion_mae - challenger_mae) / champion_mae * 100
    promote = improvement_pct >= threshold_pct
    return ChampionChallengerResult(
        champion_mae=champion_mae,
        challenger_mae=challenger_mae,
        improvement_pct=improvement_pct,
        threshold_pct=threshold_pct,
        promote=promote,
    )
