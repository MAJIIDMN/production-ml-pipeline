# Runbook

For whoever is on call. Commands use the main scenario. Add `-c configs/<name>.yaml` for another one.

## Daily check

```bash
uv run mlpipe history     # what was promoted, rejected or rolled back, and why
uv run mlpipe run-day     # runs the next day; exit status 1 means the batch was rejected
```

`run-day` prints one line:

```text
day 30  v1  psi 0.83!  auc 0.581!  v5 promoted: ROC AUC 0.605 against 0.581 (gain +0.024, needs +0.01), ahead in 99% of resamples (needs 95%)
```

| Part | Meaning |
|---|---|
| `v1` | Model that scored this day. A promotion takes effect the day after |
| `psi 0.83!` | Largest PSI over the features. `!` marks an alarm |
| `auc 0.581!` | ROC AUC on the newest three labelled days of this model. Missing until they exist |
| `v5 promoted` | A retraining ran and the gate accepted it |

Everything is under `runs/pipeline/`: `ops.db` (predictions, outcomes, day records), `quarantine/`, `store/` and `models/credit-default/v<N>/` with a `report.md` per version.

## Alarm: batch quarantined

The delivery broke the schema. Clients of that day have no score.

1. Read the reasons:

   ```bash
   cat runs/pipeline/quarantine/2025-01-12.json
   ```

   ```text
   "credit_limit: greater_than(0) failed in 80 rows (found -50000, -290000, ...)",
   "bill_1: dtype('int64') failed in 58 rows (found n/a)"
   ```

2. Ask the source for a corrected delivery. Do not edit the file by hand.
3. Replay the day:

   ```bash
   uv run mlpipe run-day 12 --corrected
   ```

In this repository `--corrected` makes the simulated source send clean data. If the schema itself is out of date, change `src/mlpipe/validation.py` with a test.

## Alarm: PSI

An input looks different from the data the model was built on. Retraining starts by itself.

1. See which feature moved. The decision log names it: `because of PSI 0.84 on pay_ratio`.
2. Compare the distributions:

   ```bash
   uv run scripts/evidently_report.py runs/pipeline --version 1 --date 2025-01-21
   ```

3. Decide whether it is a change in clients or a bug upstream, such as a unit or currency change. A bug must be fixed at the source. Retraining on it would teach the model the bug.
4. Expect rejected retrainings until outcomes from after the change arrive. With a 7-day delay the first useful model came 9 days after the change.

## Alarm: live ROC AUC

The model ranks clients clearly worse than in its gate test. If PSI is quiet, the link between inputs and outcomes changed.

1. Check that the outcomes themselves are right, for example a changed definition of default.
2. Look at the last decisions with `mlpipe history`. After three rejections in a row, consider a shorter `training.window_days`, so that old behaviour leaves the window sooner.
3. If no model is good enough, use the scores with care: tell the teams that depend on them.

## Roll back a model

```bash
uv run mlpipe rollback --reason "scores too high for new clients"
```

```text
v9 is in production
```

A running API uses v9 from the next request. No restart is needed. Repeat the command to go further back.

> [!IMPORTANT]
> A rollback does not stop retraining. If the alarm continues, the next attempt can promote a similar model. Stop the scheduler first, or raise `gate.min_gain`.

## Replay a day

```bash
uv run mlpipe run-day 12              # or with --corrected
```

A replay replaces that day's features, scores and record. It uses the day's own features and the model that is in production now, so the record shows the current version. It never starts a retraining for a day before the last attempt.

## A day crashed

The error is in the output and in the day's record. Fix the cause and run `mlpipe run-day` again: it repeats the crashed day.

## Rebuild a model version

```bash
uv run mlpipe reproduce 10
```

```text
data hash: identical
held-out scores: identical
```

`different` and exit status 1 mean the training data changed, usually because a day inside the window was replayed, or that library versions differ from those in the version's `manifest.json`.
