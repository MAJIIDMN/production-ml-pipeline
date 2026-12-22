# 0002. Replay a static dataset and inject the drift

Status: accepted, 2026-12-22

## Context

The pipeline needs daily batches, late outcomes and a change to react to. Public credit and churn datasets are single snapshots.

## Options

- Telco Customer Churn: 7,043 rows, about 100 a day for 60 days, and no clear license at its source.
- UCI Default of Credit Card Clients: 30,000 rows, CC BY 4.0, six months of payment history per client.
- Fully synthetic data.

## Decision

Use the UCI data at 400 clients a day: 15 days of history and 60 live days. Inject both kinds of drift from day 21. Inputs shift (bills up 20%, payments down 20%) and outcomes change (late payers are often rescued, clients near their limit often default). The scenario was fixed before the first full run and not adjusted afterwards.

## Consequences

- When the drift starts is known, so detection delay and recovery can be measured.
- The recovery shows that the loop works on a change that can be learned. It does not predict how much AUC a real incident would cost or give back.
- Two controls run next to it: no drift, and outcome drift only.
