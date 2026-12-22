import json

import pytest

from mlpipe.feed import DailyFeed
from mlpipe.validation import BatchRejected, quarantine, validate


@pytest.fixture
def feed(settings):
    return DailyFeed(settings.feed, settings.seed)


def test_every_regular_day_passes_even_under_drift(feed):
    for day in (1, 8, 9, 30):
        batch = feed.batch(day)
        assert validate(batch, 100) is batch


def test_a_broken_delivery_reports_every_problem_at_once(feed):
    with pytest.raises(BatchRejected) as error:
        validate(feed.batch(5), 100)
    text = str(error.value)
    assert "credit_limit: greater_than(0) failed in 20 rows" in text
    assert "bill_1: dtype" in text


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda b: b.head(40), "40 rows, expected about 100"),
        (lambda b: b.drop(columns="paid_3"), "paid_3"),
        (lambda b: b.assign(surprise=1), "surprise"),
        (lambda b: b.assign(client_id=7), "client_id"),
        (lambda b: b.assign(age=b["age"].where(b.index > 0)), "age"),
        (lambda b: b.assign(delay_1=12), "delay_1"),
    ],
    ids=["truncated", "missing column", "extra column", "duplicate ids", "null", "range"],
)
def test_each_kind_of_damage_is_named(feed, change, reason):
    with pytest.raises(BatchRejected, match=reason):
        validate(change(feed.batch(1)), 100)


def test_quarantine_keeps_the_delivery_and_the_reasons(feed, tmp_path):
    batch = feed.batch(5)
    path = quarantine(batch, ["limit below zero"], tmp_path / "quarantine", "2025-01-05")
    assert len(path.read_text().splitlines()) == len(batch) + 1
    assert json.loads(path.with_suffix(".json").read_text()) == {"reasons": ["limit below zero"]}
