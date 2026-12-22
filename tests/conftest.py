from pathlib import Path

import pandas as pd
import pytest

from mlpipe.config import Settings, load_settings
from mlpipe.feature_store import FeatureStore
from mlpipe.features import build
from mlpipe.feed import DailyFeed
from mlpipe.oplog import OpsLog

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data/sample/credit.csv"


@pytest.fixture
def settings(tmp_path) -> Settings:
    """The committed sample scenario, writing to a temporary folder."""
    return load_settings(
        ROOT / "configs/sample.yaml",
        {"runs_dir": str(tmp_path / "run"), "feed": {"path": str(SAMPLE)}},
    )


@pytest.fixture
def loaded(settings):
    """Feature store and log filled with the labelled history (days -14 to 0)."""
    feed = DailyFeed(settings.feed, settings.seed)
    store, log = FeatureStore(settings.runs_dir / "store"), OpsLog(settings.runs_dir / "ops.db")
    for day in range(feed.first_day, 1):
        store.write(build(feed.batch(day)), feed.date(day))
        log.add_labels(day, feed.date(day) + pd.Timedelta("6h"), feed.labels(day))
    return store, log
