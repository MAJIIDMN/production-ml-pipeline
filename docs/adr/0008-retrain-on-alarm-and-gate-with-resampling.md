# 0008. Retrain on every alarm after a cooldown, and let the gate decide

Status: accepted, 2026-12-22

## Context

PSI alarms on the first drifted day. Outcomes for that day arrive a week later, so a model trained at once has seen nothing new. On the sample, such a model still beat the champion by more than 0.01 ROC AUC on 300 rows, by chance.

## Options

- Wait a fixed time after the alarm before retraining.
- Retrain on the alarm, retry every few days while it lasts, and reject what does not help.

For the gate: a margin alone, or a margin plus a test that the gain survives resampling.

## Decision

Retrain when PSI or the live ROC AUC alarms, at most every 3 days. The challenger is tested on the 3 newest labelled days, which neither model was trained on. It must gain at least 0.01 and win at least 95% of 300 paired bootstrap resamples.

## Consequences

- In the main scenario three attempts are rejected before the first promotion on day 30. They cost seconds of compute and no harm.
- The pipeline needs no guess about how long labels take.
- The gate is repeated, so over many attempts a lucky challenger can still pass.
- The alarm on live ROC AUC compares a model with its own gate result. A weak model that was promoted sets a low bar, which leaves the outcome-only scenario stuck at 0.657.
