# Design

## Problem

A credit-risk model is trained once, works, and then the world changes. Clients carry larger balances, a relief programme rescues those who used to default, and others start to fail. The scores keep coming and look normal. Outcomes that would show the damage arrive weeks later.

This project runs the whole loop around such a model: daily data, checks, features, scores, monitoring, retraining and promotion. A replay with a known change on a known day then measures how fast the loop notices and how much it recovers.

## Goals

- One command replays 60 days and writes what happened each day.
- A client gets the same score from the daily batch and from the API.
- Training never sees features or outcomes from after the moment it pretends to be at.
- A new model reaches production only by beating the current one on newer data.
- Every day can be replayed, every promotion can be undone, every model version can be rebuilt.
- Tests and CI run offline in about a minute.

## Non-goals

- The best possible credit model. The model is a small gradient boosting classifier with ten features.
- Large data, high availability or several writers at once.
- A new orchestrator or feature store. The built-in ones cover this project and can be replaced.

## Architecture

```mermaid
flowchart TB
  subgraph day["Daily run (daily.py on dag.py)"]
    ING[ingest] --> VAL[validate]
    VAL --> FEA[features]
    FEA --> SCO[score]
    FEA --> DRI[input drift]
    SCO --> SDR[score drift]
    LAB[labels of day - 7] --> PER[live ROC AUC]
    DRI --> RET{alarm and<br/>cooldown over?}
    PER --> RET
    RET -->|yes| TRA[train challenger]
    TRA --> GAT{gate}
  end
  FEED[(daily feed)] --> ING
  FEED --> LAB
  VAL -->|rejected| QUA[(quarantine)]
  FEA --> OFF[(Parquet snapshots)]
  FEA --> ONL[(SQLite online rows)]
  OFF -->|point-in-time join| TRA
  GAT -->|better| REG[(registry:<br/>production pointer)]
  GAT -->|not better| LOG[(decision log)]
  REG --> SCO
  REG --> API[POST /predict]
  ONL --> API
  SCO --> OPS[(operations log)]
  API --> OPS
  LAB --> OPS
```

| Module | Interface | What it hides |
|---|---|---|
| `feed.py` | `DailyFeed.batch(day)`, `.labels(day)` | Dealing clients to days, the injected drift, the broken delivery |
| `validation.py` | `validate(batch, expected_rows)`, raises `BatchRejected` | The Pandera schema and turning its failures into readable reasons |
| `features.py` | `build(records)` | Every feature definition |
| `feature_store.py` | `FeatureStore.write`, `.as_of`, `.online` | File layout, atomic writes, the point-in-time join |
| `training.py` | `training_config(...)`, `train(config)` | tabkit stages for labelled features and the newest-days split |
| `registry.py` | `ModelRegistry.save`, `.production`, `.promote`, `.rollback` | Version folders, the pointer, the decision log |
| `gate.py` | `judge(outcome, challenger, champion, gate)` | Margin and paired bootstrap |
| `monitoring.py` | `input_drift`, `score_drift`, `live_performance` | PSI and its reference, the live ROC AUC |
| `scoring.py` | `Scorer.score(ids)`, `.score_day(day, features, time)` | Loading the production model, following the pointer, logging |
| `dag.py` | `run_steps(steps)` | Order, skipping, timing |
| `daily.py` | `Pipeline.init`, `.run_day`, `.retrain` | How the pieces above form a day |
| `simulate.py` | `simulate(settings, days)` | The replay and its evaluation with full outcomes |

tabkit supplies the model stages, metrics, version folders and PSI ([ADR 0001](adr/0001-build-on-tabkit.md)).

## Data flow of one day

Take day 30 with a 7-day label delay.

1. **Ingest** fetches the records of 400 clients.
2. **Validate** checks types, ranges, unique ids and row count. A failure moves the batch to `quarantine/` with its reasons, and the steps that need it are skipped.
3. **Features** turns records into ten features and writes them once to both sides of the store.
4. **Score** uses the production model and logs each prediction with the model version.
5. **Input drift** compares today's features with the rows the production model was built from. The score is the largest PSI.
6. **Labels** of day 23 arrive and go to the operations log.
7. **Live ROC AUC** pools the three newest labelled days that the production model scored itself.
8. **Retrain** starts if either signal alarms and the last attempt is at least 3 days old. It joins the outcomes of the last 28 labelled days (up to day 23) to the features known when each client was scored, trains on the older ones and tests on days 21 to 23.
9. **The gate** scores the same three days with the production model and compares.
10. A promoted model scores from day 31.

## What must stay true

| Rule | How it is kept | Test |
|---|---|---|
| Batch and API give the same score | One feature frame fills both sides of the store, one code path predicts | `test_online_and_batch_scores_are_identical` |
| Training sees no later features | `as_of` joins the newest snapshot at or before the scoring time | `test_a_later_snapshot_never_reaches_an_earlier_row` |
| A replay sees no later features | `score_day` uses the day's own features, and online rows never go back in time | `test_replaying_a_day_ignores_features_that_came_later` |
| Neither model was trained on the gate's rows | The test days are the newest labelled days. The champion's training ended before its own test days | `test_the_newest_days_are_held_out` |
| A saved version can be rebuilt | Its config names the store, the log and the days | `test_a_saved_version_can_be_rebuilt_exactly` |
| A new model is not blamed for its predecessor | Live ROC AUC counts only predictions of the production version | `test_a_new_model_is_not_judged_by_its_predecessors_predictions` |

## Decisions

| Decision | Record |
|---|---|
| Train through tabkit | [0001](adr/0001-build-on-tabkit.md) |
| Replay a static dataset with injected drift | [0002](adr/0002-replay-a-static-dataset.md) |
| Small DAG runner, Prefect optional | [0003](adr/0003-small-dag-runner.md) |
| File feature store instead of Feast | [0004](adr/0004-file-feature-store.md) |
| Registry in files, MLflow optional | [0005](adr/0005-registry-files-mlflow-optional.md) |
| PSI for alarms, Evidently for reports | [0006](adr/0006-psi-for-alarms-evidently-for-reports.md) |
| No protected attributes | [0007](adr/0007-leave-out-protected-attributes.md) |
| Retrain on alarm, gate with resampling | [0008](adr/0008-retrain-on-alarm-and-gate-with-resampling.md) |
| Reject whole batches | [0009](adr/0009-quarantine-whole-batches.md) |

## Reading the main scenario

The [timeline](../reports/pipeline/timeline.md) shows three effects worth knowing before trusting such a system.

**Detection is fast and does not help at first.** PSI alarms on day 21. The models trained on days 21, 24 and 27 contain no outcome from after the change, and the gate rejects them. The first model that contains some is promoted on day 30.

**Recovery is gradual.** On day 30 most of the training window is still old. Each later model holds more new days, and the alarm stops after the fifth promotion, on day 45.

**PSI rises after the first promotion.** `pay_ratio` is exactly 1 for clients who pay in full, and the drift moves them to 0.667. PSI depends on which quantile bin that spike falls into, and the bins come from the reference rows of the model in production. The size of a large PSI therefore says little. Whether it crosses the threshold matters.

## Failure modes

| What fails | What happens |
|---|---|
| Broken or truncated delivery | Batch quarantined, scores skipped, labels still processed, exit status 1 |
| Any other error in a step | The day is recorded as crashed, the error is raised, and the next `run-day` runs the same day again |
| Crash while writing | Snapshots and the production pointer are written aside and renamed. SQLite writes are transactions |
| Bad model promoted | `mlpipe rollback` moves the pointer, and the API follows on the next request |
| No model yet | The API answers 503 |
| Client without features | The API answers 404, batch scoring leaves the client out and reports the count |
| MLflow unreachable | Warning, the run continues |
| Outcomes change, inputs do not | PSI is silent. The live ROC AUC alarms one label delay later |
| Two schedulers at once | Not protected. Version numbers could collide, so run one |

## Testing

- **Behaviour at module interfaces.** Tests call the functions in the table above and check results, not internals.
- **The real flow on real rows.** `test_daily.py` runs 14 days on the committed sample: quarantine, drift, a rejected retraining, cooldown, replay, crash.
- **Exact equality** where it is promised: batch against API, offline against online, saved against rebuilt.
- **CI** runs lint, tests and a 30-day replay without network access to the data.
- **By hand:** the MLflow, Prefect and Evidently integrations each ran once on the development machine. The compose file has never run.

## What would change at scale

| Now | Later | When |
|---|---|---|
| Parquet per day, read in full for training | Feast on a warehouse, partitions pruned by date | A year of data, or several models sharing features |
| SQLite for online rows and logs | Redis for features, Postgres for logs | More than one API host |
| One process per day | Prefect or Dagster deployment with retries and alerts | More than one pipeline |
| Batch-sized PSI threshold set by hand | Threshold derived from batch size, or a test with a controlled false alarm rate | Batches of varying size |
| Promotion switches all traffic | Shadow run, then a share of the traffic | Wrong scores cost money |
| Fixed drift threshold and cooldown only | A scheduled retraining as well, so that a weak model is challenged without an alarm | Before real use |
