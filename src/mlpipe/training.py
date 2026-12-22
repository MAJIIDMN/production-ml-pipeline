"""Trains a challenger through tabkit, from features as they were when each client was scored.

The dataset and the split are tabkit stages, so a saved version's config.yaml can be rerun.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from tabkit.config import PipelineConfig
from tabkit.core.registry import DATASETS, SPLITS
from tabkit.core.schema import DataSchema, Split
from tabkit.pipeline import RunResult, prepare, run

from mlpipe.config import Settings
from mlpipe.feature_store import FeatureStore
from mlpipe.features import CATEGORICAL, FEATURES, NUMERIC
from mlpipe.oplog import OpsLog

SCHEMA = {
    "target": "defaulted",
    "time": "event_time",
    "id": "client_id",
    "numeric": NUMERIC,
    "categorical": CATEGORICAL,
}


class LabelledFeaturesParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    store: Path
    log: Path
    first_day: int
    last_day: int


class LabelledFeatures:
    def __init__(self, params: LabelledFeaturesParams):
        self.params = params

    def load(self) -> pd.DataFrame:
        p = self.params
        frame = FeatureStore(p.store).as_of(OpsLog(p.log).labels(p.first_day, p.last_day))
        if frame.empty:
            raise ValueError(
                f"no labelled clients with features on days {p.first_day}-{p.last_day}"
            )
        return frame


@DATASETS.register("labelled_features", LabelledFeaturesParams)
def labelled_features(params: LabelledFeaturesParams) -> LabelledFeatures:
    """Labels joined to the features that were known when each client was scored."""
    return LabelledFeatures(params)


class NewestDaysParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    test_days: int = Field(3, ge=1)


class NewestDays:
    respects_time = True

    def __init__(self, params: NewestDaysParams):
        self.test_days = params.test_days

    def split(self, frame: pd.DataFrame, schema: DataSchema) -> Split:
        dates = frame[schema.time].dt.normalize()
        days = sorted(dates.unique())
        if len(days) <= self.test_days:
            raise ValueError(f"{len(days)} labelled days leave nothing to train on")
        is_test = dates >= days[-self.test_days]
        return Split(frame[~is_test], frame.iloc[:0], frame[is_test])


@SPLITS.register("newest_days", NewestDaysParams)
def newest_days(params: NewestDaysParams) -> NewestDays:
    """The newest labelled days are the test slice; everything older trains the model."""
    return NewestDays(params)


def training_config(settings: Settings, store: Path, log: Path, last_day: int) -> PipelineConfig:
    """tabkit config for a model trained on the labelled window that ends on `last_day`."""
    t = settings.training
    first_day = max(last_day - t.window_days + 1, 1 - settings.feed.history_days)
    return PipelineConfig.model_validate(
        {
            "name": settings.name,
            "description": f"Trained on labelled days {first_day} to {last_day}.",
            "seed": settings.seed,
            "plugins": ["mlpipe.training"],
            "dataset": {
                "impl": "labelled_features",
                "store": str(store),
                "log": str(log),
                "first_day": first_day,
                "last_day": last_day,
            },
            "schema": SCHEMA,
            "split": {"impl": "newest_days", "test_days": t.test_days},
            "model": t.model.model_dump(),
            "threshold": {"impl": "fixed", "threshold": t.flag_at},
            "metrics": ["roc_auc", "pr_auc", "brier", "log_loss"],
        }
    )


def train(config: PipelineConfig) -> tuple[RunResult, pd.DataFrame]:
    """Fit one model. Also returns its rows: features, outcome, and `score` on the test days.

    The rows are the monitoring reference: features from the whole window, scores only where the
    model had not seen the outcome.
    """
    result = run(config)
    _, feats = prepare(config)
    rows = feats.frame.reset_index(drop=True)
    test = NewestDays(NewestDaysParams(**config.split.params)).split(rows, config.data_schema).test
    rows["score"] = pd.Series(result.model.predict_proba(test), index=test.index)
    return result, rows[["client_id", "event_time", "defaulted", *FEATURES, "score"]]
