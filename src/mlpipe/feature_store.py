"""File-based feature store: Parquet snapshots for training, SQLite key-value rows for serving.

Both sides are written by the same call from the same frame, so they cannot disagree.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

KEYS = ["client_id", "event_time"]


class FeatureStore:
    def __init__(self, root: Path):
        self.offline_dir = Path(root) / "offline"
        self.online_path = Path(root) / "online.db"

    def write(self, features: pd.DataFrame, event_time: pd.Timestamp) -> None:
        """Store one batch of features, valid from `event_time`. Writing a batch again replaces it."""
        if features["client_id"].duplicated().any():
            raise ValueError("a batch may hold each client only once")
        self.offline_dir.mkdir(parents=True, exist_ok=True)
        target = self._partition(event_time)
        partial = target.with_suffix(".part")
        features.assign(event_time=event_time).to_parquet(partial, index=False)
        partial.replace(target)
        self._write_online(features, event_time)

    def _partition(self, event_time: pd.Timestamp) -> Path:
        return self.offline_dir / f"{event_time:%Y-%m-%dT%H%M%S}.parquet"

    def _write_online(self, features: pd.DataFrame, event_time: pd.Timestamp) -> None:
        values = features.drop(columns="client_id").to_dict("records")
        rows = [
            (int(client), event_time.isoformat(), json.dumps(v))
            for client, v in zip(features["client_id"], values, strict=True)
        ]
        with closing(sqlite3.connect(self.online_path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS online"
                " (client_id INTEGER PRIMARY KEY, event_time TEXT NOT NULL, features TEXT NOT NULL)"
            )
            # Replaying an old day must not overwrite a newer snapshot.
            db.executemany(
                "INSERT INTO online VALUES (?, ?, ?) ON CONFLICT (client_id) DO UPDATE SET"
                " event_time = excluded.event_time, features = excluded.features"
                " WHERE excluded.event_time >= online.event_time",
                rows,
            )

    def online(self, client_ids: list[int]) -> pd.DataFrame:
        """Latest features per known client, in the order asked. Unknown clients are left out."""
        if not self.online_path.exists():
            return pd.DataFrame(columns=KEYS)
        found = []
        with closing(sqlite3.connect(self.online_path)) as db:
            for client in client_ids:
                row = db.execute(
                    "SELECT event_time, features FROM online WHERE client_id = ?", (int(client),)
                ).fetchone()
                if row:
                    found.append({"client_id": client, "event_time": row[0], **json.loads(row[1])})
        if not found:
            return pd.DataFrame(columns=KEYS)
        out = pd.DataFrame(found)
        return out.assign(event_time=pd.to_datetime(out["event_time"]))

    def as_of(self, entities: pd.DataFrame) -> pd.DataFrame:
        """Point-in-time join: for each (client_id, event_time), the newest features known then.

        Rows without any earlier snapshot are dropped.
        """
        if entities.empty:
            return pd.DataFrame()
        wanted = entities.assign(event_time=_micros(entities["event_time"]))
        snapshots = self._snapshots(until=wanted["event_time"].max())
        if snapshots.empty:
            return snapshots
        joined = pd.merge_asof(
            wanted.sort_values("event_time", kind="stable"),
            snapshots.rename(columns={"event_time": "features_at"}).sort_values("features_at"),
            left_on="event_time",
            right_on="features_at",
            by="client_id",
        )
        return joined[joined["features_at"].notna()].reset_index(drop=True)

    def _snapshots(self, until: pd.Timestamp) -> pd.DataFrame:
        files = [
            p for p in sorted(self.offline_dir.glob("*.parquet")) if p <= self._partition(until)
        ]
        if not files:
            return pd.DataFrame()
        out = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
        return out.assign(event_time=_micros(out["event_time"]))


def _micros(times: pd.Series) -> pd.Series:
    # merge_asof refuses keys whose datetime units differ.
    return times.astype("datetime64[us]")
