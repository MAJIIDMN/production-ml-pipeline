import json

import pandas as pd
import pytest

from mlpipe.feed import EndOfFeed
from mlpipe.simulate import simulate, summarise, write


@pytest.fixture(scope="module")
def short_run(tmp_path_factory):
    from conftest import ROOT, SAMPLE

    from mlpipe.config import load_settings

    settings = load_settings(
        ROOT / "configs/sample.yaml",
        {"runs_dir": str(tmp_path_factory.mktemp("sim")), "feed": {"path": str(SAMPLE)}},
    )
    return settings, *simulate(settings, 10)


def test_timeline_has_one_row_per_day_with_signals_and_actions(short_run):
    _, timeline, summary = short_run
    assert timeline["day"].tolist() == list(range(1, 11))
    assert timeline.loc[4, "action"] == "batch quarantined"
    assert timeline["drift_active"].tolist() == [False] * 8 + [True] * 2
    assert timeline["auc"].notna().sum() == 9
    assert summary["clients_scored"] == 900
    assert (summary["drift_starts"], summary["first_alarm"]) == (9, 9)


def test_until_a_promotion_both_auc_columns_describe_the_same_model(short_run):
    _, timeline, _ = short_run
    v1 = timeline[timeline["model_version"] == 1]
    pd.testing.assert_series_equal(v1["auc"], v1["first_model_auc"], check_names=False)


def test_reports_hold_the_timeline(short_run, tmp_path):
    _, timeline, summary = short_run
    write(timeline, summary, tmp_path)
    assert len(pd.read_csv(tmp_path / "timeline.csv")) == 10
    assert json.loads((tmp_path / "summary.json").read_text())["days"] == 10
    assert "| 5 |  | v1 |" in (tmp_path / "timeline.md").read_text()


def test_a_folder_that_is_not_a_run_is_never_deleted(settings):
    settings.runs_dir.mkdir(parents=True)
    (settings.runs_dir / "thesis.docx").touch()
    with pytest.raises(FileExistsError, match="not deleting it"):
        simulate(settings, 1)
    assert (settings.runs_dir / "thesis.docx").exists()


@pytest.mark.parametrize("days", [0, 31])
def test_days_beyond_the_data_are_refused_before_anything_runs(settings, days):
    with pytest.raises(EndOfFeed, match="1 to 30"):
        simulate(settings, days)
    assert not settings.runs_dir.exists()


def test_phases_split_on_model_and_drift_state(settings):
    n = 6
    timeline = pd.DataFrame(
        {
            "day": range(8, 8 + n),
            "drift_active": [False, True, True, True, True, True],
            "model_version": [1, 1, 1, 1, 2, 2],
            "scored": 100,
            "psi": [0.1, 0.9, 0.9, 0.9, 0.3, 0.1],
            "psi_alarm": [False, True, True, True, False, False],
            "auc_alarm": False,
            "auc": [0.8, 0.6, 0.6, 0.6, 0.7, 0.7],
            "first_model_auc": [0.8] + [0.6] * 5,
            "action": ["", "v2 rejected", "", "v3 promoted", "", ""],
        }
    )
    summary = summarise(timeline, settings)
    assert [(p["days"], p["model"]) for p in summary["phases"]] == [
        ("8-8", "v1"),
        ("9-11", "v1"),
        ("12-13", "v2"),
    ]
    assert summary["alarm_days_without_drift"] == 0
    assert (summary["first_alarm"], summary["first_promotion_after_drift"]) == (9, 11)
    assert summary["retrainings"] == 2
