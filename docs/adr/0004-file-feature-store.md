# 0004. Use a file-based feature store instead of Feast

Status: accepted, 2026-12-22

## Context

Training needs features as they were when each client was scored. Serving needs the latest features quickly. If the two are computed differently, the model sees other inputs in production than in training.

## Options

- Feast with a local provider. Version 0.69.0 resolves to pandas 2.3.3, while the rest of the project runs on pandas 3.
- Compute features inside the API and again in training.
- Parquet snapshots for training and a SQLite table for serving, behind one class.

## Decision

Write `FeatureStore` with three methods: `write`, `as_of` (point-in-time join) and `online`. One `write` fills both sides from the same frame.

## Consequences

- Tests check that both sides return identical values and that a later snapshot never reaches an earlier row.
- `as_of` reads every snapshot up to the last requested time. That is fine for 75 files and wrong for years of data.
- There is no expiry: the API serves a client's last known features however old they are, and returns their date.

Moving to Feast would keep the callers and replace the class. The definitions would look like this (not run):

```python
client = Entity(name="client", join_keys=["client_id"])
credit_features = FeatureView(
    name="credit_features",
    entities=[client],
    ttl=timedelta(days=40),
    schema=[Field(name="utilisation", dtype=Float64), Field(name="pay_ratio", dtype=Float64)],
    source=FileSource(path="store/offline", timestamp_field="event_time"),
)
```

`as_of` maps to `get_historical_features` and `online` to `get_online_features`.
