import pytest
from conftest import ROOT
from pydantic import ValidationError

from mlpipe.config import load_settings


@pytest.mark.parametrize("name", ["pipeline", "no-drift", "concept-only", "sample"])
def test_committed_configs_are_valid(name):
    assert load_settings(ROOT / f"configs/{name}.yaml").name == "credit-default"


def test_child_config_overrides_only_what_it_names():
    settings = load_settings(ROOT / "configs/concept-only.yaml")
    assert settings.feed.drift.balance_growth == 1.0
    assert settings.feed.drift.relief == 0.7


def test_null_turns_drift_off():
    assert load_settings(ROOT / "configs/no-drift.yaml").feed.drift is None


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"training": {"test_days": 28}}, "smaller than training.window_days"),
        ({"feed": {"history_days": 3}}, "larger than training.test_days"),
        ({"feed": {"label_delay_days": 15}}, "larger than feed.label_delay_days"),
        ({"feed": {"drift": {"from_day": 30, "to_day": 20}}}, "before drift.from_day"),
        ({"gate": {"margin": 0.1}}, "Extra inputs"),
        ({"name": "../elsewhere"}, "should match pattern"),
    ],
)
def test_bad_settings_are_rejected_with_a_reason(overrides, message):
    with pytest.raises(ValidationError, match=message):
        load_settings(ROOT / "configs/pipeline.yaml", overrides)
