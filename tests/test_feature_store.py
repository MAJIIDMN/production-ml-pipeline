import pandas as pd
import pytest

from mlpipe import features
from mlpipe.feature_store import FeatureStore
from mlpipe.feed import DailyFeed

MONDAY, TUESDAY, WEDNESDAY = pd.date_range("2025-01-06", periods=3)


@pytest.fixture
def store(tmp_path):
    return FeatureStore(tmp_path)


def rows(**values):
    return pd.DataFrame({"client_id": list(range(1, 1 + len(values["x"]))), **values})


def ask(*pairs):
    return pd.DataFrame(pairs, columns=["client_id", "event_time"])


def test_training_rows_see_the_newest_snapshot_that_existed_then(store):
    store.write(rows(x=[1.0]), MONDAY)
    store.write(rows(x=[2.0]), WEDNESDAY)
    joined = store.as_of(ask((1, TUESDAY), (1, WEDNESDAY + pd.Timedelta("6h"))))
    assert joined["x"].tolist() == [1.0, 2.0]


def test_a_later_snapshot_never_reaches_an_earlier_row(store):
    store.write(rows(x=[1.0]), MONDAY)
    before = store.as_of(ask((1, TUESDAY)))
    store.write(rows(x=[99.0]), WEDNESDAY)
    pd.testing.assert_frame_equal(store.as_of(ask((1, TUESDAY))), before)


def test_rows_without_an_earlier_snapshot_are_dropped(store):
    store.write(rows(x=[1.0]), TUESDAY)
    assert store.as_of(ask((1, MONDAY))).empty
    assert store.as_of(ask((1, MONDAY), (1, TUESDAY), (2, TUESDAY)))["client_id"].tolist() == [1]


def test_online_serves_the_latest_snapshot_in_the_order_asked(store):
    store.write(rows(x=[1.0, 2.0]), MONDAY)
    store.write(rows(x=[10.0]), TUESDAY)
    served = store.online([2, 404, 1])
    assert served["client_id"].tolist() == [2, 1]
    assert served["x"].tolist() == [2.0, 10.0]
    assert served["event_time"].tolist() == [MONDAY, TUESDAY]


def test_replaying_an_old_day_fixes_history_but_not_the_online_row(store):
    store.write(rows(x=[1.0]), MONDAY)
    store.write(rows(x=[2.0]), TUESDAY)
    store.write(rows(x=[1.5]), MONDAY)
    assert store.online([1])["x"].tolist() == [2.0]
    assert store.as_of(ask((1, MONDAY)))["x"].tolist() == [1.5]


def test_an_empty_store_has_no_features(store):
    assert store.online([1]).empty
    assert store.as_of(ask((1, MONDAY))).empty


def test_a_batch_with_a_repeated_client_is_refused(store):
    with pytest.raises(ValueError, match="only once"):
        store.write(pd.DataFrame({"client_id": [1, 1], "x": [1.0, 2.0]}), MONDAY)


def test_online_and_offline_agree_exactly_on_real_features(store, settings):
    built = features.build(DailyFeed(settings.feed, settings.seed).batch(1))
    store.write(built, MONDAY)
    clients = built["client_id"].tolist()
    online = store.online(clients)[features.FEATURES]
    offline = store.as_of(ask(*[(c, MONDAY) for c in clients]))[features.FEATURES]
    pd.testing.assert_frame_equal(online, offline, check_exact=True)
    pd.testing.assert_frame_equal(online, built[features.FEATURES], check_exact=True)
