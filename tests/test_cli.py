"""The operator's commands, in the order the runbook uses them."""

import pandas as pd
import pytest
from conftest import ROOT, SAMPLE
from typer.testing import CliRunner

from mlpipe.cli import app


@pytest.fixture(scope="module")
def mlpipe(tmp_path_factory):
    root = tmp_path_factory.mktemp("cli")
    scenario = ["-c", str(ROOT / "configs/sample.yaml"), "-o", f"runs_dir={root}/run"]
    scenario += ["-o", f"feed.path={SAMPLE}", "-o", "feed.broken_days=[2]"]
    runner = CliRunner()

    def call(*args):
        return runner.invoke(app, [*map(str, args), *scenario])

    call.root = root
    assert "v1 is in production" in call("init").output
    return call


def test_init_twice_keeps_the_model(mlpipe):
    assert "already initialised" in mlpipe("init").output


def test_a_broken_day_exits_non_zero_and_its_replay_succeeds(mlpipe):
    assert mlpipe("run-day").output.startswith("day  1")
    broken = mlpipe("run-day")
    assert broken.exit_code == 1
    assert "credit_limit" in broken.output
    assert mlpipe("run-day", 2, "--corrected").exit_code == 0


def test_batch_scoring_counts_unknown_clients(mlpipe):
    clients, out = mlpipe.root / "clients.csv", mlpipe.root / "scores.csv"
    known = pd.read_csv(SAMPLE)["ID"].head(4500)
    pd.DataFrame({"client_id": [*known, 999_999]}).to_csv(clients, index=False)
    result = mlpipe("score", clients, "--out", out)
    assert "of 4501 clients" in result.output
    # Only clients that have already arrived have features: at least the 1,500 of the history.
    scored = pd.read_csv(out)["client_id"]
    assert 1500 <= len(scored) < 4500
    assert 999_999 not in set(scored)


def test_a_version_can_be_reproduced(mlpipe):
    result = mlpipe("reproduce", 1)
    assert result.exit_code == 0
    assert result.output.count("identical") == 2


def test_history_names_the_production_model(mlpipe):
    lines = mlpipe("history").output.splitlines()
    assert lines[0].startswith("day 0: v1 promoted because of first model")
    assert lines[-1] == "in production: v1"


@pytest.mark.parametrize(
    ("command", "message"),
    [
        (["run-day", 99], "live days are 1 to 30"),
        (["reproduce", 42], "no version 42"),
        (["rollback", "--reason", "x"], "nothing to roll back to"),
        (["simulate", "--days", 99], "1 to 30"),
        (["history", "-o", "name=other"], "run `mlpipe init`"),
    ],
)
def test_operator_mistakes_get_one_line_instead_of_a_traceback(mlpipe, command, message):
    result = mlpipe(*command)
    assert result.exit_code == 2
    assert message in result.output
    assert "Traceback" not in result.output
