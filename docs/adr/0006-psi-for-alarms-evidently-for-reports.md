# 0006. Alarm on PSI and use Evidently only for reports

Status: accepted, 2026-12-22

## Context

The daily run needs one drift number per feature. People looking into an alarm want to see distributions.

## Options

- Evidently in the daily run. Version 0.7.23 fails to import with pandas 3.1.2, needed 223 MB in a test, and writes a 4.6 MB page per report.
- PSI from tabkit in the daily run, and Evidently on demand.

## Decision

The largest PSI over the features is the drift score, with an alarm at 0.25. `scripts/evidently_report.py` compares one day with a model's reference in an environment of its own, which `uv run` builds from the script header.

## Consequences

- The threshold belongs to a batch size. PSI noise grows as batches shrink: over the first 8 days, 400 clients a day stay below 0.06 and the 100-client sample reaches 0.29. The sample config uses 0.5.
- A feature with many identical values reacts strongly. `pay_ratio` is exactly 1 for clients who pay in full, so a uniform change moves them all into another bin.
- PSI cannot see a change in outcomes. The live ROC AUC covers that, one label delay later.
