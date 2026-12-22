"""Batch and online scoring share one model path but look up features differently."""

import pandas as pd
import pytest

from mlpipe.daily import Pipeline


@pytest.fixture
def pipeline(settings):
    pipeline = Pipeline(settings)
    pipeline.init()
    pipeline.run_day(1)
    return pipeline


def test_replaying_a_day_ignores_features_that_came_later(pipeline):
    before = pipeline.log.predictions(1)
    client = int(before["client_id"][0])
    newer = pipeline.store.online([client]).drop(columns="event_time")
    newer[["delay_last", "delay_max", "months_late"]] = 6.0
    pipeline.store.write(newer, pipeline.feed.date(20))

    pipeline.run_day(1)

    pd.testing.assert_frame_equal(pipeline.log.predictions(1), before)
    online = pipeline.scorer.score([client])["score"][0]
    assert online != before["score"][0]


def test_an_mlflow_outage_does_not_stop_the_retraining(pipeline, monkeypatch):
    def down(*_):
        raise ConnectionError("tracking server is down")

    monkeypatch.setattr("mlpipe.daily.log_to_mlflow", down)
    pipeline.settings.mlflow = True
    with pytest.warns(UserWarning, match="v2 was not logged to MLflow: tracking server is down"):
        decision = pipeline.retrain(day=1, last_labelled=0, trigger="test")
    assert pipeline.registry.decisions()[-1] == decision
