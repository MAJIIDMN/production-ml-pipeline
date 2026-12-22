"""Pipeline settings, loaded from YAML. Relative paths resolve against the working directory."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from tabkit.config import deep_merge
from tabkit.core.registry import StageSpec


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Drift(_Strict):
    """What changes in the feed between `from_day` and `to_day`, both included."""

    from_day: int = Field(21, ge=1)
    to_day: int = Field(60, ge=1)
    balance_growth: float = Field(1.0, gt=0, description="Multiplies every bill amount.")
    payment_factor: float = Field(1.0, ge=0, description="Multiplies every payment amount.")
    relief: float = Field(0, ge=0, le=1, description="Share of late payers' defaults that vanish.")
    squeeze: float = Field(
        0, ge=0, le=1, description="Share of on-time clients near their limit who now default."
    )

    @model_validator(mode="after")
    def _ordered(self) -> Drift:
        if self.to_day < self.from_day:
            raise ValueError("drift.to_day is before drift.from_day")
        return self

    def active(self, day: int) -> bool:
        return self.from_day <= day <= self.to_day


class Feed(_Strict):
    path: Path = Field(description="CSV in the UCI column layout.")
    start: date = Field(date(2025, 1, 1), description="Calendar date of day 1.")
    history_days: int = Field(15, ge=2, description="Labelled days before day 1.")
    rows_per_day: int = Field(400, ge=1)
    label_delay_days: int = Field(7, ge=0, description="Days until a cohort's outcome is known.")
    broken_days: list[int] = Field(
        default_factory=list, description="Days whose first delivery arrives corrupted."
    )
    drift: Drift | None = None


class Training(_Strict):
    model: StageSpec = StageSpec(impl="hgb")
    window_days: int = Field(28, ge=2, description="Most recent labelled days used, test included.")
    test_days: int = Field(3, ge=1, description="Newest labelled days, kept for the gate.")
    flag_at: float = Field(0.5, ge=0, le=1, description="Scores at or above this are flagged.")

    @model_validator(mode="after")
    def _room_to_train(self) -> Training:
        if self.test_days >= self.window_days:
            raise ValueError("training.test_days must be smaller than training.window_days")
        return self


class Gate(_Strict):
    min_gain: float = Field(0.01, ge=0, description="ROC AUC a challenger must add to win.")
    min_win_rate: float = Field(
        0.95, ge=0, le=1, description="Share of bootstrap resamples the challenger must win."
    )
    min_rows: int = Field(300, ge=1, description="Fewer labelled test rows than this: no verdict.")


class Monitoring(_Strict):
    psi_alarm: float = Field(0.25, gt=0, description="Alarm when any feature's PSI reaches this.")
    auc_drop: float = Field(0.05, gt=0, description="Alarm when live ROC AUC falls this far.")
    auc_days: int = Field(3, ge=1, description="Labelled cohorts pooled for the live ROC AUC.")
    cooldown_days: int = Field(3, ge=1, description="Days between two retraining attempts.")


class Settings(_Strict):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    seed: int = 0
    runs_dir: Path = Path("runs/pipeline")
    mlflow: bool = Field(
        False, description="Also log each trained version to MLflow (extra `mlflow`)."
    )
    feed: Feed
    training: Training = Training()
    gate: Gate = Gate()
    monitoring: Monitoring = Monitoring()

    @model_validator(mode="after")
    def _enough_history(self) -> Settings:
        if self.training.test_days >= self.feed.history_days:
            raise ValueError("feed.history_days must be larger than training.test_days")
        if self.feed.label_delay_days >= self.feed.history_days:
            raise ValueError("feed.history_days must be larger than feed.label_delay_days")
        return self


def load_settings(path: str | Path, overrides: dict[str, Any] | None = None) -> Settings:
    """Load YAML; `extends: other.yaml` (relative to this file) is merged underneath."""
    path = Path(path)
    data = yaml.safe_load(path.read_text()) or {}
    if parent := data.pop("extends", None):
        data = deep_merge(yaml.safe_load((path.parent / parent).read_text()), data)
    return Settings.model_validate(deep_merge(data, overrides or {}))
