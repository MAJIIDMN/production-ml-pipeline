"""The daily flow on the committed sample: drift starts on day 9, day 5 arrives broken."""

import pytest
from conftest import sample_scenario

from mlpipe.daily import Pipeline
from mlpipe.feed import EndOfFeed


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    """One pipeline taken from its first model to day 14."""
    settings = sample_scenario(tmp_path_factory.mktemp("daily"))
    pipeline = Pipeline(settings)
    pipeline.init()
    for day in range(1, 15):
        pipeline.run_day(day)
    return pipeline


def day(pipeline, number):
    return next(r for r in pipeline.log.days() if r["day"] == number)


def test_a_normal_day_scores_everyone_and_leaves_the_model_alone(ran):
    record = day(ran, 1)
    assert set(record["steps"].values()) == {"ok"}
    assert record["scored"] == 100
    assert not record["input_drift"]["alarm"]
    assert record["decision"] is None


def test_a_broken_delivery_is_quarantined_while_labels_still_arrive(ran):
    record = day(ran, 5)
    assert record["steps"]["validate"] == "failed"
    assert record["steps"]["score"] == record["steps"]["retrain"] == "skipped"
    assert record["steps"]["labels"] == "ok"
    assert "credit_limit" in record["errors"]["validate"]
    assert (ran.quarantine_dir / "2025-01-05.csv").exists()


def test_drift_is_noticed_the_day_it_starts(ran):
    assert not day(ran, 8)["input_drift"]["alarm"]
    first = day(ran, 9)
    assert first["input_drift"]["alarm"]
    assert "PSI" in first["decision"]["trigger"]


def test_retraining_before_new_labels_arrive_does_not_replace_the_model(ran):
    # On day 9 the newest label is from day 2, so the challenger never saw the new behaviour.
    decision = day(ran, 9)["decision"]
    assert decision["event"] == "rejected"
    assert ran.registry.production() == decision["from"] == 1


def test_attempts_respect_the_cooldown(ran):
    assert [r["day"] for r in ran.log.days() if r["decision"]] == [9, 12]


def test_live_auc_waits_for_labels(ran):
    assert day(ran, 9)["performance"] is None
    assert day(ran, 10)["performance"]["rows"] == 300
    # Day 5 was never scored, so the window on day 12 reaches back to day 2.
    assert day(ran, 12)["performance"]["rows"] == 300


def test_a_new_model_is_not_judged_by_its_predecessors_predictions(ran):
    ran.registry.promote(2)
    assert ran.run_day(14)["performance"] is None
    ran.registry.rollback(day=14, reason="test")
    assert ran.run_day(14)["performance"]["rows"] == 300


def test_replaying_the_corrected_day_fills_the_gap_and_can_be_repeated(ran):
    for _ in range(2):
        record = ran.run_day(5, corrected=True)
        assert record["steps"]["score"] == "ok"
        assert record["decision"] is None
    assert len(ran.log.predictions(5)) == 100
    assert ran.next_day() == 15


def test_an_orchestrator_can_wrap_every_step(ran):
    seen = []
    ran.run_day(2, wrap=lambda step: seen.append(step.name) or step)
    assert {"ingest", "validate", "features", "score", "labels", "retrain"} <= set(seen)


def test_unexpected_errors_are_recorded_and_raised(ran, monkeypatch):
    def explode(*_):
        raise OSError("disk full")

    monkeypatch.setattr(ran.store, "write", explode)
    with pytest.raises(OSError, match="disk full"):
        ran.run_day(1)
    assert day(ran, 1)["errors"] == {"features": "disk full"}


def test_a_crashed_day_is_the_next_one_to_run(ran, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(ran.store, "write", lambda *_: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            ran.run_day(15)
    assert ran.next_day() == 15
    ran.run_day(15)
    assert ran.next_day() == 16


@pytest.mark.parametrize("number", [0, 31])
def test_a_day_outside_the_feed_leaves_no_record(ran, number):
    before = ran.log.days()
    with pytest.raises(EndOfFeed, match="live days are 1 to 30"):
        ran.run_day(number)
    assert ran.log.days() == before
