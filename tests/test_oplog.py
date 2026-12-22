import pandas as pd
import pytest

from mlpipe.oplog import OpsLog

NOON = pd.Timestamp("2025-01-01 12:00")


@pytest.fixture
def log(tmp_path):
    return OpsLog(tmp_path / "ops.db")


def prediction(client, score, day=1, source="batch"):
    return {
        "request_id": f"{source}:{day}:{client}",
        "source": source,
        "day": day,
        "client_id": client,
        "model_version": 1,
        "score": score,
        "flag": score >= 0.5,
    }


def test_outcomes_hold_only_predictions_whose_label_arrived(log):
    log.add_predictions([prediction(1, 0.2), prediction(2, 0.9)])
    log.add_labels(1, NOON, pd.DataFrame({"client_id": [2, 3], "defaulted": [1, 0]}))
    known = log.outcomes(1, 1)
    assert known[["client_id", "score", "defaulted"]].values.tolist() == [[2, 0.9, 1]]


def test_replaying_a_day_replaces_its_predictions(log):
    log.add_predictions([prediction(1, 0.2)])
    log.add_predictions([prediction(1, 0.4)])
    assert log.predictions(1)["score"].tolist() == [0.4]


def test_online_requests_do_not_count_as_batch_predictions(log):
    log.add_predictions([prediction(1, 0.2), prediction(1, 0.7, source="api")])
    assert log.predictions(1)["score"].tolist() == [0.2]


def test_labels_are_read_by_day_range(log):
    for day in (1, 2, 3):
        log.add_labels(day, NOON, pd.DataFrame({"client_id": [day], "defaulted": [0]}))
    assert log.labels(2, 3)["client_id"].tolist() == [2, 3]


def test_day_records_survive_reopening(log):
    log.save_day(2, {"day": 2})
    log.save_day(1, {"day": 1, "status": "failed"})
    log.save_day(1, {"day": 1, "status": "ok"})
    assert OpsLog(log.path).days() == [{"day": 1, "status": "ok"}, {"day": 2}]
