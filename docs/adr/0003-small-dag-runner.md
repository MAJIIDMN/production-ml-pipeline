# 0003. Run the day on a small DAG runner, with Prefect as an option

Status: accepted, 2026-12-22

## Context

The day has nine steps with dependencies. When a batch is rejected, its features and scores must be skipped while older labels still arrive.

## Options

- Prefect, Dagster or Airflow as a requirement. Prefect alone resolves to 105 packages and starts a server.
- A plain function that calls the steps in order.
- A list of steps with dependencies and a runner of about 40 lines.

## Decision

Write the runner (`dag.py`). `Pipeline.steps(day)` returns the steps, and `run_day` accepts a `wrap` function that an orchestrator can use to turn each step into its own task. `flows/prefect_daily.py` does this for Prefect.

## Consequences

- Tests and CI run the real daily flow without a server.
- The runner has no retries, schedules or UI. Those come from Prefect, or from the loop in `docker-compose.yml`.
