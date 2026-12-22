# 0005. Keep the registry in files and make MLflow optional

Status: accepted, 2026-12-22

## Context

The API must know which version is in production, and every promotion needs a record. MLflow offers both. Measured on this machine, importing it and logging one run took 200 MB of memory, and MLflow 3.19 refuses its plain file store unless an environment variable allows it.

## Options

- MLflow registry with a database, required for every run.
- tabkit version folders plus a production pointer and a decision log.

## Decision

Use the folders. `production.json` holds the production versions in order, `decisions.jsonl` every promotion, rejection and rollback. With `mlflow: true` each trained version is also logged to MLflow after the gate has decided.

## Consequences

- Rollback is a pointer change, and the API follows it on the next request.
- If the MLflow server is down, the run continues with a warning.
- Model files are pickles. Load only registries that this pipeline wrote.
