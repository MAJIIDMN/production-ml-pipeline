"""Operations log in SQLite: every prediction served, every outcome that arrived, every day run."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pandas as pd

TABLES = """
CREATE TABLE IF NOT EXISTS predictions (
    request_id TEXT PRIMARY KEY, source TEXT NOT NULL, day INTEGER, client_id INTEGER NOT NULL,
    model_version INTEGER NOT NULL, score REAL NOT NULL, flag INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS predictions_by_day ON predictions (day);
CREATE TABLE IF NOT EXISTS labels (
    day INTEGER NOT NULL, client_id INTEGER NOT NULL, event_time TEXT NOT NULL,
    defaulted INTEGER NOT NULL, PRIMARY KEY (day, client_id));
CREATE TABLE IF NOT EXISTS days (day INTEGER PRIMARY KEY, record TEXT NOT NULL);
"""


class OpsLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript(TABLES)

    def add_predictions(self, rows: list[dict[str, Any]]) -> None:
        """Rows with a known `request_id` are replaced, so a day can be replayed."""
        self._many(
            "INSERT OR REPLACE INTO predictions VALUES"
            " (:request_id, :source, :day, :client_id, :model_version, :score, :flag)",
            rows,
        )

    def add_labels(self, day: int, event_time: pd.Timestamp, labels: pd.DataFrame) -> None:
        """Outcomes of the clients scored on `day`; `event_time` is when they were scored."""
        rows = [
            {"day": day, "client": int(c), "at": event_time.isoformat(), "defaulted": int(d)}
            for c, d in zip(labels["client_id"], labels["defaulted"], strict=True)
        ]
        self._many("INSERT OR REPLACE INTO labels VALUES (:day, :client, :at, :defaulted)", rows)

    def labels(self, first_day: int, last_day: int) -> pd.DataFrame:
        frame = self._query(
            "SELECT client_id, event_time, defaulted FROM labels WHERE day BETWEEN ? AND ?"
            " ORDER BY day, client_id",
            (first_day, last_day),
        )
        return frame.assign(event_time=pd.to_datetime(frame["event_time"]))

    def predictions(self, day: int) -> pd.DataFrame:
        """Batch predictions of one day."""
        return self._query(
            "SELECT client_id, model_version, score, flag FROM predictions"
            " WHERE day = ? AND source = 'batch' ORDER BY client_id",
            (day,),
        )

    def outcomes(self, first_day: int, last_day: int) -> pd.DataFrame:
        """Batch predictions whose outcome is known."""
        return self._query(
            "SELECT p.day, p.client_id, p.model_version, p.score, l.defaulted FROM predictions p"
            " JOIN labels l ON l.day = p.day AND l.client_id = p.client_id"
            " WHERE p.source = 'batch' AND p.day BETWEEN ? AND ? ORDER BY p.day, p.client_id",
            (first_day, last_day),
        )

    def save_day(self, day: int, record: dict[str, Any]) -> None:
        self._many("INSERT OR REPLACE INTO days VALUES (?, ?)", [(day, json.dumps(record))])

    def days(self) -> list[dict[str, Any]]:
        """Records of the days run so far, oldest first."""
        frame = self._query("SELECT record FROM days ORDER BY day")
        return [json.loads(r) for r in frame["record"]]

    def _many(self, sql: str, rows: list) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executemany(sql, rows)

    def _query(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        with closing(sqlite3.connect(self.path)) as db:
            return pd.read_sql_query(sql, db, params=params)
