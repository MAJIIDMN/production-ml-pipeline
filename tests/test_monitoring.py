import numpy as np
import pandas as pd
import pytest

from mlpipe.config import Monitoring
from mlpipe.features import build
from mlpipe.feed import DailyFeed
from mlpipe.monitoring import input_drift, live_performance, score_drift


@pytest.fixture
def history(settings):
    feed = DailyFeed(settings.feed, settings.seed)
    return pd.concat([build(feed.batch(d)) for d in range(-14, 1)], ignore_index=True)


def test_regular_days_stay_below_the_alarm(settings, history):
    feed = DailyFeed(settings.feed, settings.seed)
    for day in (1, 4, 8):
        drift = input_drift(history, build(feed.batch(day)), settings.monitoring)
        assert not drift["alarm"], drift


def test_shifted_inputs_raise_the_alarm_and_name_the_feature(settings, history):
    feed = DailyFeed(settings.feed, settings.seed)
    drift = input_drift(history, build(feed.batch(9)), settings.monitoring)
    assert drift["alarm"]
    assert drift["feature"] == "pay_ratio"
    assert drift["score"] == max(drift["psi"].values())


def test_an_outcome_only_change_is_invisible_to_psi(settings, history):
    drift = settings.feed.drift.model_copy(update={"balance_growth": 1.0, "payment_factor": 1.0})
    feed = DailyFeed(settings.feed.model_copy(update={"drift": drift}), settings.seed)
    assert not input_drift(history, build(feed.batch(9)), settings.monitoring)["alarm"]


def test_score_drift_compares_with_held_out_scores_only():
    reference = pd.DataFrame({"score": [np.nan] * 100 + list(np.linspace(0, 1, 100))})
    assert score_drift(reference, pd.Series(np.linspace(0, 1, 100))) == pytest.approx(0)
    assert score_drift(reference, pd.Series(np.linspace(0.8, 1, 100))) > 0.25


def outcomes(defaulted):
    return pd.DataFrame({"score": [0.1, 0.2, 0.3, 0.4], "defaulted": defaulted})


def test_live_auc_alarm_compares_with_the_expected_value():
    config = Monitoring(auc_drop=0.05)
    assert not live_performance(outcomes([0, 0, 1, 1]), 0.8, config)["alarm"]
    fallen = live_performance(outcomes([0, 1, 0, 1]), 0.8, config)
    assert (fallen["auc"], fallen["alarm"]) == (0.75, True)


def test_no_verdict_while_all_outcomes_are_equal():
    assert live_performance(outcomes([0, 0, 0, 0]), 0.8, Monitoring()) is None
