"""Model registry: tabkit version folders, one production pointer and a log of every decision."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from tabkit.pipeline import RunResult
from tabkit.versions import Bundle, load_bundle, save_version


class NoProductionModel(LookupError):
    """Nothing has been promoted yet."""


class NothingToRollBack(ValueError):
    """The first production model has no predecessor."""


class ModelRegistry:
    def __init__(self, root: Path, name: str):
        self.root, self.name = Path(root), name
        self._pointer = self.root / name / "production.json"
        self._decisions = self.root / name / "decisions.jsonl"

    def save(self, result: RunResult, rows: pd.DataFrame) -> int:
        """Store a trained model with the rows it was built from; returns its version number."""
        folder = save_version(result, self.root)
        rows.to_parquet(folder / "reference.parquet", index=False)
        return int(folder.name.removeprefix("v"))

    def load(self, version: int) -> Bundle:
        return load_bundle(self.folder(version))

    def reference(self, version: int) -> pd.DataFrame:
        """Rows the version was built from; `score` is set on its test days only."""
        return pd.read_parquet(self.folder(version) / "reference.parquet")

    def folder(self, version: int) -> Path:
        folder = self.root / self.name / f"v{version}"
        if not (folder / "model.joblib").exists():
            raise FileNotFoundError(f"{self.name} has no version {version} in {self.root}")
        return folder

    def production(self) -> int:
        """The version that serves predictions."""
        return self._stack()[-1]

    def has_production(self) -> bool:
        return self._pointer.exists()

    def promote(self, version: int) -> None:
        self.folder(version)
        self._point([*(self._stack() if self.has_production() else []), version])

    def rollback(self, day: int | None, reason: str) -> int:
        """Return to the version that was in production before the current one."""
        *earlier, current = self._stack()
        if not earlier:
            raise NothingToRollBack(
                f"v{current} is the first production model; nothing to roll back to"
            )
        self._point(earlier)
        self.record(
            {
                "day": day,
                "event": "rollback",
                "version": earlier[-1],
                "from": current,
                "reason": reason,
            }
        )
        return earlier[-1]

    def record(self, decision: dict[str, Any]) -> None:
        with self._decisions.open("a") as f:
            f.write(json.dumps(decision) + "\n")

    def decisions(self) -> list[dict[str, Any]]:
        if not self._decisions.exists():
            return []
        return [json.loads(line) for line in self._decisions.read_text().splitlines()]

    def _stack(self) -> list[int]:
        if not self.has_production():
            raise NoProductionModel(f"{self.name} has no production model; run `mlpipe init`")
        return json.loads(self._pointer.read_text())["versions"]

    def _point(self, versions: list[int]) -> None:
        # Written aside and renamed: a reader sees the old pointer or the new one, never half.
        partial = self._pointer.with_suffix(".part")
        partial.write_text(json.dumps({"production": versions[-1], "versions": versions}) + "\n")
        partial.replace(self._pointer)
