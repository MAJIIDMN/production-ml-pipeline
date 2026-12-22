import pytest

from mlpipe.dag import Step, run_steps


def fail():
    raise RuntimeError("no data")


def test_outputs_flow_to_dependents_in_the_order_they_are_named():
    results = run_steps(
        [
            Step("join", lambda b, a: f"{b}{a}", ("b", "a")),
            Step("a", lambda: "A"),
            Step("b", lambda a: a.lower(), ("a",)),
        ]
    )
    assert results["join"].output == "aA"


def test_a_failure_skips_dependents_and_nothing_else():
    results = run_steps(
        [
            Step("bad", fail),
            Step("child", lambda x: x, ("bad",)),
            Step("grandchild", lambda x: x, ("child",)),
            Step("other", lambda: 1),
        ]
    )
    assert {n: r.status for n, r in results.items()} == {
        "bad": "failed",
        "child": "skipped",
        "grandchild": "skipped",
        "other": "ok",
    }
    assert str(results["bad"].error) == "no data"


def test_a_step_returning_none_still_counts_as_done():
    results = run_steps(
        [Step("quiet", lambda: None), Step("next", lambda x: x is None, ("quiet",))]
    )
    assert results["next"].output is True


@pytest.mark.parametrize(
    ("steps", "message"),
    [
        ([Step("a", fail), Step("a", fail)], "unique"),
        ([Step("a", fail, ("ghost",))], "ghost"),
        ([Step("a", fail, ("b",)), Step("b", fail, ("a",))], "cycle"),
    ],
)
def test_malformed_graphs_are_refused_before_anything_runs(steps, message):
    with pytest.raises(ValueError, match=message):
        run_steps(steps)
