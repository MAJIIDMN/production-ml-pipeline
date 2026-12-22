import numpy as np
import pandas as pd
import pytest

from mlpipe.config import Gate
from mlpipe.gate import judge

OUTCOME = pd.Series([0, 1] * 200)
PERFECT = OUTCOME.to_numpy(dtype=float)
# Swaps 40 of 200 pairs: ROC AUC 0.8.
GOOD = np.where(np.arange(400) < 80, 1 - PERFECT, PERFECT)
USELESS = np.zeros(400)


def test_a_better_challenger_is_promoted():
    verdict = judge(OUTCOME, PERFECT, GOOD, Gate())
    assert verdict.promote
    assert (verdict.challenger_auc, verdict.champion_auc) == (1.0, pytest.approx(0.8))


def test_a_gain_below_the_margin_is_rejected():
    assert not judge(OUTCOME, GOOD, GOOD, Gate(min_gain=0.01)).promote
    verdict = judge(OUTCOME, PERFECT, GOOD, Gate(min_gain=0.3))
    assert not verdict.promote
    assert "1.000 against 0.800 (gain +0.200, needs +0.3)" in verdict.reason


def test_a_lucky_gain_on_few_rows_is_not_enough():
    # Same quality, independent noise: with this seed the challenger is ahead by more than 0.01.
    rng = np.random.default_rng(2)
    outcome = pd.Series(rng.integers(0, 2, 300))
    champion, challenger = outcome.to_numpy() + rng.normal(0, 2, (2, 300))
    verdict = judge(outcome, challenger, champion, Gate())
    assert verdict.challenger_auc - verdict.champion_auc > 0.01
    assert verdict.win_rate < 0.95
    assert not verdict.promote


def test_the_first_model_only_has_to_beat_chance():
    assert judge(OUTCOME, GOOD, None, Gate()).promote
    assert not judge(OUTCOME, USELESS, None, Gate()).promote


@pytest.mark.parametrize("rows", [slice(0, 100), slice(0, 400, 2)], ids=["few", "one class"])
def test_too_little_evidence_keeps_the_champion(rows):
    verdict = judge(OUTCOME[rows], PERFECT[rows], USELESS[rows], Gate())
    assert not verdict.promote
    assert "too few" in verdict.reason
