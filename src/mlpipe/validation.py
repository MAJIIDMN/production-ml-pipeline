"""Batch validation. One bad row rejects the whole batch: a partial load hides upstream bugs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pandera.pandas as pa

from mlpipe.source import MONTHS

# A delivery with fewer rows than this share of the expected volume is treated as truncated.
MIN_VOLUME = 0.5
AMOUNT = pa.Column("int64")

SCHEMA = pa.DataFrameSchema(
    {
        "client_id": pa.Column("int64", pa.Check.gt(0), unique=True),
        "credit_limit": pa.Column("int64", pa.Check.gt(0)),
        "sex": pa.Column("int64", pa.Check.isin([1, 2])),
        "education": pa.Column("int64", pa.Check.in_range(0, 6)),
        "marriage": pa.Column("int64", pa.Check.in_range(0, 3)),
        "age": pa.Column("int64", pa.Check.in_range(18, 100)),
        **{f"delay_{m}": pa.Column("int64", pa.Check.in_range(-2, 9)) for m in MONTHS},
        **{f"bill_{m}": AMOUNT for m in MONTHS},
        **{f"paid_{m}": pa.Column("int64", pa.Check.ge(0)) for m in MONTHS},
    },
    strict=True,
)


class BatchRejected(ValueError):
    """The batch failed validation. `reasons` has one entry per failed check."""

    def __init__(self, reasons: list[str]):
        super().__init__("; ".join(reasons))
        self.reasons = reasons


def validate(batch: pd.DataFrame, expected_rows: int) -> pd.DataFrame:
    """Return the batch unchanged, or raise BatchRejected with every problem found."""
    reasons = []
    if len(batch) < MIN_VOLUME * expected_rows:
        reasons.append(f"{len(batch)} rows, expected about {expected_rows}")
    try:
        SCHEMA.validate(batch, lazy=True)
    except pa.errors.SchemaErrors as e:
        reasons += _summarise(e.failure_cases)
    if reasons:
        raise BatchRejected(reasons)
    return batch


def _summarise(cases: pd.DataFrame) -> list[str]:
    out = []
    for (column, check), group in cases.groupby(["column", "check"], dropna=False, sort=False):
        name = "table" if pd.isna(column) else column
        examples = ", ".join(dict.fromkeys(str(v) for v in group["failure_case"].head(20)))
        rows = f" in {n} rows" if (n := group["index"].notna().sum()) else ""
        out.append(f"{name}: {check} failed{rows} (found {examples[:80]})")
    return out


def quarantine(batch: pd.DataFrame, reasons: list[str], folder: Path, label: str) -> Path:
    """Keep the rejected delivery and the reasons, so someone can inspect it."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{label}.csv"
    batch.to_csv(path, index=False)
    path.with_suffix(".json").write_text(json.dumps({"reasons": reasons}, indent=2) + "\n")
    return path
