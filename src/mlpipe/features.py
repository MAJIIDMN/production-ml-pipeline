"""Feature definitions. Training, batch scoring and the API all read the output of `build`."""

from __future__ import annotations

import pandas as pd

from mlpipe.source import MONTHS

NUMERIC = [
    "credit_limit",
    "utilisation",
    "utilisation_mean",
    "balance_trend",
    "pay_ratio",
    "last_payment_share",
    "delay_last",
    "delay_max",
    "months_late",
]
CATEGORICAL = ["education"]
FEATURES = [*CATEGORICAL, *NUMERIC]


def build(records: pd.DataFrame) -> pd.DataFrame:
    """One row of features per client record.

    `sex`, `marriage` and `age` stay out: a lender should not price on them (docs/adr/0007).
    """
    limit = records["credit_limit"].astype(float)
    bills = records[[f"bill_{m}" for m in MONTHS]].astype(float)
    paid = records[[f"paid_{m}" for m in MONTHS]].astype(float)
    delays = records[[f"delay_{m}" for m in MONTHS]].astype(float)
    # A payment in month m settles the bill of the month before, m + 1.
    billed = bills.iloc[:, 1:].clip(lower=0).sum(axis=1)
    settled = paid.iloc[:, :-1].sum(axis=1)
    return pd.DataFrame(
        {
            "client_id": records["client_id"].astype("int64"),
            "education": records["education"].astype("int64").astype(str).astype(object),
            "credit_limit": limit,
            "utilisation": bills["bill_1"] / limit,
            "utilisation_mean": bills.mean(axis=1) / limit,
            "balance_trend": (bills["bill_1"] - bills["bill_6"]) / limit,
            "pay_ratio": (settled / billed.where(billed > 0)).clip(upper=2),
            "last_payment_share": paid["paid_1"] / limit,
            "delay_last": delays["delay_1"],
            "delay_max": delays.max(axis=1),
            "months_late": (delays > 0).sum(axis=1).astype(float),
        }
    )
