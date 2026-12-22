"""The promotion gate: a challenger replaces the champion only by beating it on newer data."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from mlpipe.config import Gate


@dataclass(frozen=True)
class Verdict:
    promote: bool
    reason: str
    rows: int
    challenger_auc: float | None = None
    champion_auc: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def judge(
    outcome: pd.Series, challenger: np.ndarray, champion: np.ndarray | None, gate: Gate
) -> Verdict:
    """Compare both models on the same labelled rows, which neither was trained on.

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
    better = new - old >= gate.min_gain
    sign = "at least" if better else "less than"
    reason = f"ROC AUC {new:.3f} against {old:.3f}: gain is {sign} {gate.min_gain:g}"
    return Verdict(better, reason, rows, new, old)
