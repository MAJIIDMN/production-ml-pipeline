import numpy as np
import pandas as pd
import pytest

from mlpipe.features import FEATURES
from mlpipe.registry import ModelRegistry
from mlpipe.training import train, training_config


@pytest.fixture
def config(settings, loaded):
    store, log = loaded
    return training_config(settings, store.offline_dir.parent, log.path, last_day=0)


def test_the_newest_days_are_held_out(config):
    result, rows = train(config)
    split = result.metrics["split"]
    assert (split["train"]["rows"], split["test"]["rows"]) == (1200, 300)
    assert split["train"]["to"] < split["test"]["from"]
    assert rows["score"].notna().sum() == 300
    assert rows.loc[rows["score"].notna(), "event_time"].min() > pd.Timestamp("2024-12-29")
    assert result.metrics["test"]["scores"]["raw"]["roc_auc"] > 0.65


def test_the_window_forgets_old_days(settings, loaded):
    store, log = loaded
    settings.training.window_days = 5
    config = training_config(settings, store.offline_dir.parent, log.path, last_day=0)
    result, _ = train(config)
    assert result.metrics["data"]["rows"] == 500


def test_a_saved_version_can_be_rebuilt_exactly(config, tmp_path):
    registry = ModelRegistry(tmp_path / "models", config.name)
    version = registry.save(*train(config))
    bundle = registry.load(version)

    again, rows = train(bundle.config)
    assert again.metrics["data"]["hash"] == bundle.manifest["data_hash"]
    saved = registry.reference(version).astype(rows.dtypes)
    pd.testing.assert_frame_equal(rows, saved, check_exact=True)


def test_saved_model_scores_like_the_one_in_memory(config, tmp_path):
    registry = ModelRegistry(tmp_path / "models", config.name)
    version = registry.save(*train(config))
    held_out = registry.reference(version).dropna(subset="score")
    scored = registry.load(version).score(held_out[["client_id", "event_time", *FEATURES]])
    np.testing.assert_array_equal(scored["score"], held_out["score"])


def test_training_without_labels_says_so(settings, loaded):
    store, log = loaded
    config = training_config(settings, store.offline_dir.parent, log.path, last_day=0)
    config.dataset.first_day = config.dataset.last_day = 20
    with pytest.raises(ValueError, match="no labelled clients with features on days 20-20"):
        train(config)
