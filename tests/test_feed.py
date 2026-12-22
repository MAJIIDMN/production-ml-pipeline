import pandas as pd
import pytest

from mlpipe.feed import BILLS, DailyFeed, EndOfFeed


def feed(settings, **changes):
    return DailyFeed(settings.feed.model_copy(update=changes), settings.seed)


def test_every_client_arrives_exactly_once(settings):
    f = feed(settings, broken_days=[])
    assert (f.first_day, f.last_day) == (-14, 30)
    ids = pd.concat([f.batch(d)["client_id"] for d in range(f.first_day, f.last_day + 1)])
    assert len(ids) == 4500
    assert ids.is_unique


def test_days_outside_the_data_are_refused(settings):
    with pytest.raises(EndOfFeed, match="-14 to 30"):
        feed(settings).batch(31)


def test_batches_never_carry_the_outcome(settings):
    f = feed(settings)
    assert "defaulted" not in f.batch(1)
    assert f.labels(1)["client_id"].tolist() == f.batch(1)["client_id"].tolist()


def test_the_feed_is_reproducible(settings):
    pd.testing.assert_frame_equal(feed(settings).batch(10), feed(settings).batch(10))
    pd.testing.assert_frame_equal(feed(settings).labels(10), feed(settings).labels(10))


def test_drift_changes_inputs_and_outcomes_only_inside_its_window(settings):
    drifting, plain = feed(settings), feed(settings, drift=None)
    pd.testing.assert_frame_equal(drifting.batch(8), plain.batch(8))
    pd.testing.assert_frame_equal(drifting.labels(8), plain.labels(8))
    assert drifting.batch(9)[BILLS].sum().sum() == pytest.approx(
        1.2 * plain.batch(9)[BILLS].sum().sum(), rel=1e-4
    )
    assert (drifting.labels(9)["defaulted"] != plain.labels(9)["defaulted"]).any()


def test_concept_change_moves_risk_from_late_payers_to_full_balances(settings):
    drift = settings.feed.drift.model_copy(update={"relief": 1.0, "squeeze": 1.0})
    f = feed(settings, drift=drift)
    seen, outcome = f.batch(9), f.labels(9)["defaulted"]
    late = seen["delay_1"] > 0
    near_limit = seen["bill_1"] / seen["credit_limit"] > 0.7
    assert outcome[late].sum() == 0
    assert outcome[~late & near_limit].all()


def test_a_broken_day_is_fixed_by_the_second_delivery(settings):
    f = feed(settings)
    assert (f.batch(5)["credit_limit"] < 0).any()
    assert (f.batch(5, corrected=True)["credit_limit"] > 0).all()
