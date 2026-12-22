"""Runs the daily pipeline as a Prefect flow, one task per step. Needs `uv sync --extra prefect`.

uv run --extra prefect python flows/prefect_daily.py configs/pipeline.yaml
"""

import sys
from dataclasses import replace

from prefect import flow, task
from prefect.cache_policies import NO_CACHE

from mlpipe.config import load_settings
from mlpipe.daily import Pipeline


@flow(name="daily", log_prints=True)
def daily(config: str = "configs/pipeline.yaml", day: int | None = None) -> None:
    """Run the next day, or the given one, after training the first model if there is none."""
    pipeline = Pipeline(load_settings(config))
    if not pipeline.registry.has_production():
        pipeline.init()
    record = pipeline.run_day(
        pipeline.next_day() if day is None else day,
        # Results are DataFrames that the pipeline already stores, so Prefect keeps no copy.
        wrap=lambda step: replace(
            step, run=task(step.run, name=step.name, cache_policy=NO_CACHE, persist_result=False)
        ),
    )
    print(f"day {record['day']}: {record['steps']}")


if __name__ == "__main__":
    daily(*sys.argv[1:2])
