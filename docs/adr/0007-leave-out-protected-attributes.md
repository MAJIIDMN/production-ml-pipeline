# 0007. Leave sex, marital status and age out of the model

Status: accepted, 2026-12-22

## Context

The dataset has all three. Many jurisdictions forbid or restrict their use in credit decisions.

## Options

- Use every column for the best score.
- Leave them out of the features and keep them in the raw records.

## Decision

`features.build` never returns them, and a test checks that. The raw columns stay available for a later fairness report.

## Consequences

- The cost in ROC AUC was not measured.
- Leaving a column out does not make a model fair, because other columns can stand in for it. A fairness check is on the roadmap.
