# 0001. Train through tabkit, pinned by tag

Status: accepted, 2026-12-22

## Context

Model stages, metrics, run reports, versioned model folders and PSI are the same for any tabular project. tabkit already has them, with tests.

## Options

- Call scikit-learn directly and write the reports and version folders here.
- Copy the parts of tabkit that are needed.
- Depend on a tabkit tag and plug this project's data and split into it.

## Decision

Depend on `tabkit` v0.1.2. The labelled features and the newest-days split are registered as tabkit stages. Everything about running daily (feed, stores, gate, monitoring, retraining) lives here.

## Consequences

- A saved version holds a complete config, so `mlpipe reproduce` can rerun it.
- Another model is a config change: `training.model: {impl: lightgbm}` with the `lightgbm` extra.
- The day needs no calibration slice, so scores are used as the model gives them and the flag is a fixed cut-off at 0.5.
