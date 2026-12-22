"""A small DAG runner: steps in dependency order, and a failure skips only what depends on it."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from graphlib import TopologicalSorter
from time import perf_counter
from typing import Any


@dataclass(frozen=True)
class Step:
    """`run` receives the outputs of `needs`, in that order."""

    name: str
    run: Callable[..., Any]
    needs: tuple[str, ...] = ()


@dataclass
class StepResult:
    name: str
    status: str  # ok, failed or skipped
    output: Any = None
    error: Exception | None = None
    seconds: float = 0.0


def run_steps(steps: list[Step]) -> dict[str, StepResult]:
    by_name = {step.name: step for step in steps}
    if len(by_name) != len(steps):
        raise ValueError("step names must be unique")
    if unknown := {n for step in steps for n in step.needs} - set(by_name):
        raise ValueError(f"steps depend on unknown steps {sorted(unknown)}")
    order = TopologicalSorter({step.name: step.needs for step in steps}).static_order()
    results: dict[str, StepResult] = {}
    for name in order:
        step = by_name[name]
        inputs = [results[n] for n in step.needs]
        if any(r.status != "ok" for r in inputs):
            results[name] = StepResult(name, "skipped")
            continue
        started = perf_counter()
        try:
            result = StepResult(name, "ok", step.run(*[r.output for r in inputs]))
        except Exception as e:
            result = StepResult(name, "failed", error=e)
        result.seconds = perf_counter() - started
        results[name] = result
    return results
