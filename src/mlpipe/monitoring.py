"""Monitoring: input drift and score drift per day, ROC AUC once outcomes arrive."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.metrics import roc_auc_score
from tabkit.monitor import drift_table, psi

from mlpipe.config import Monitoring
from mlpipe.features import CATEGORICAL, NUMERIC


def input_drift(reference: pd.DataFrame, today: pd.DataFrame, config: Monitoring) -> dict[str, Any]:
    """PSI of every feature against the rows the production model was built from.

    The drift score is the largest PSI: one broken input is enough to hurt a model.
    """
    table = drift_table(reference, today, NUMERIC, CATEGORICAL)
    worst = table[0]
    return {
        "score": worst["psi"],
        "feature": worst["column"],
        "psi": {row["column"]: row["psi"] for row in table},
        "alarm": worst["psi"] >= config.psi_alarm,
    }


def score_drift(reference: pd.DataFrame, scores: pd.Series) -> float:
    """PSI of today's scores against the model's scores on its own held-out days."""
    return psi(reference["score"].dropna(), scores)


def auc(rows: pd.DataFrame) -> float:
    return float(roc_auc_score(rows["defaulted"], rows["score"]))


def live_performance(
    outcomes: pd.DataFrame, expected_auc: float, config: Monitoring
) -> dict[str, Any] | None:
    """ROC AUC on recent predictions whose outcome is known, against the gate's test result."""
    if outcomes["defaulted"].nunique() < 2:
        return None
    live = auc(outcomes)
    return {
        "auc": live,
        "expected_auc": expected_auc,
        "rows": len(outcomes),
        "alarm": live <= expected_auc - config.auc_drop,
    }
