"""Replays the static dataset as a daily feed, with delayed labels, drift and broken deliveries.

Day 1 is the first live day. Days 0, -1, ... are labelled history for the first model.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from mlpipe import source
from mlpipe.config import Drift
from mlpipe.config import Feed as FeedConfig

BILLS = [f"bill_{m}" for m in source.MONTHS]
PAYMENTS = [f"paid_{m}" for m in source.MONTHS]
NEAR_LIMIT = 0.7


class EndOfFeed(ValueError):
    """The requested day lies outside the data."""


class DailyFeed:
    def __init__(self, config: FeedConfig, seed: int = 0):
        self.config, self.seed = config, seed
        # The source has no dates and is not in random order, so clients are dealt to days at random.
        self._clients = source.read(config.path).sample(frac=1, random_state=seed)
        self.first_day = 1 - config.history_days
        self.last_day = len(self._clients) // config.rows_per_day - config.history_days

    def date(self, day: int) -> pd.Timestamp:
        return pd.Timestamp(self.config.start) + timedelta(days=day - 1)

    def batch(self, day: int, corrected: bool = False) -> pd.DataFrame:
        """The day's client records, without outcomes. `corrected` asks for a second delivery."""
        batch = self._cohort(day).drop(columns="defaulted")
        if day in self.config.broken_days and not corrected:
            return _corrupt(batch)
        return batch

    def labels(self, day: int) -> pd.DataFrame:
        """Outcomes of the clients seen on `day`; they are known `label_delay_days` later."""
        return self._cohort(day)[["client_id", "defaulted"]]

    def _cohort(self, day: int) -> pd.DataFrame:
        if not self.first_day <= day <= self.last_day:
            raise EndOfFeed(f"day {day} is outside the feed ({self.first_day} to {self.last_day})")
        start = (day - self.first_day) * self.config.rows_per_day
        cohort = self._clients.iloc[start : start + self.config.rows_per_day]
        drift = self.config.drift
        if drift and drift.active(day):
            rng = np.random.default_rng([self.seed, day - self.first_day])
            cohort = _drifted(cohort, drift, rng)
        return cohort.reset_index(drop=True)


def _drifted(cohort: pd.DataFrame, drift: Drift, rng: np.random.Generator) -> pd.DataFrame:
    out = cohort.copy()
    out[BILLS] = (out[BILLS] * drift.balance_growth).round().astype("int64")
    out[PAYMENTS] = (out[PAYMENTS] * drift.payment_factor).round().astype("int64")
    late = out["delay_1"] > 0
    near_limit = out["bill_1"] / out["credit_limit"] > NEAR_LIMIT
    draw = rng.random(len(out))
    out.loc[late & (draw < drift.relief), "defaulted"] = 0
    out.loc[~late & near_limit & (draw < drift.squeeze), "defaulted"] = 1
    return out


def _corrupt(batch: pd.DataFrame) -> pd.DataFrame:
    """A plausible upstream bug: amounts sent as text for some rows, limits negated for others."""
    out = batch.copy()
    out["credit_limit"] = out["credit_limit"].where(out.index % 5 != 0, -out["credit_limit"])
    out["bill_1"] = out["bill_1"].astype(object).where(out.index % 7 != 0, "n/a")
    return out
