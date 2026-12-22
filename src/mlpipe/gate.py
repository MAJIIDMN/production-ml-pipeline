"""The promotion gate: a challenger replaces the champion only by beating it on newer data."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from mlpipe.config import Gate

RESAMPLES = 300


@dataclass(frozen=True)
class Verdict:
    promote: bool
    reason: str
    rows: int
    challenger_auc: float | None = None
    champion_auc: float | None = None
    win_rate: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def judge(
    outcome: pd.Series, challenger: np.ndarray, champion: np.ndarray | None, gate: Gate
) -> Verdict:
    """Compare both models on the same labelled rows, which neither was trained on.

    The gain must reach the margin and also hold up when the rows are resampled, because a few
    hundred rows can favour either of two equal models by more than the margin.
    Without a champion the challenger only needs to rank better than chance.
    """
    rows = len(outcome)
    if rows < gate.min_rows or outcome.nunique() < 2:
        return Verdict(False, f"{rows} labelled rows are too few to compare", rows)
    new = float(roc_auc_score(outcome, challenger))
    if champion is None:
        better = new > 0.5
        reason = "first model" if better else f"ROC AUC {new:.3f} is no better than chance"
        return Verdict(better, reason, rows, new)
    old = float(roc_auc_score(outcome, champion))
    wins = _win_rate(outcome.to_numpy(), challenger, champion)
    better = new - old >= gate.min_gain and wins >= gate.min_win_rate
    reason = (
        f"ROC AUC {new:.3f} against {old:.3f} (gain {new - old:+.3f}, needs {gate.min_gain:+g}), "
        f"ahead in {wins:.0%} of resamples (needs {gate.min_win_rate:.0%})"
    )
    return Verdict(better, reason, rows, new, old, wins)


def _win_rate(outcome: np.ndarray, challenger: np.ndarray, champion: np.ndarray) -> float:
    """Share of bootstrap resamples in which the challenger has the higher ROC AUC."""
    rng = np.random.default_rng(0)
    wins = 0
    for _ in range(RESAMPLES):
        rows = rng.integers(0, len(outcome), len(outcome))
        y = outcome[rows]
        if y.min() != y.max():
            wins += roc_auc_score(y, challenger[rows]) > roc_auc_score(y, champion[rows])
    return float(wins / RESAMPLES)
