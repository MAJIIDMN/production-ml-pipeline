# 0009. Reject a whole batch when one row fails

Status: accepted, 2026-12-22

## Context

On day 12 a delivery arrives with negative limits and text in an amount column.

## Options

- Drop the bad rows and continue with the rest.
- Reject the batch, keep it with the reasons, and replay the day once the source has fixed it.

## Decision

Reject the batch. The rows that look right came through the same broken export. Clients of that day get no score until the replay, and `run-day` exits with status 1 so that a scheduler notices.

## Consequences

- One bad row delays a day. A source that is always slightly dirty would need row-level rules.
- Any day can be replayed. The replay uses that day's own features and the model in production now.
- A replay adds training rows, so versions whose window covers that day no longer reproduce exactly. `mlpipe reproduce` reports this.
