"""The daily run: ingest, validate, featurise, score, monitor and, when needed, retrain."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import pandas as pd
from tabkit.tracking import log_to_mlflow

from mlpipe import features, monitoring, validation
from mlpipe.config import Settings
from mlpipe.dag import Step, StepResult, run_steps
from mlpipe.feature_store import FeatureStore
from mlpipe.feed import DailyFeed, EndOfFeed
from mlpipe.gate import judge
from mlpipe.oplog import OpsLog
from mlpipe.registry import ModelRegistry
from mlpipe.scoring import Scorer
from mlpipe.training import train, training_config

# Features are computed at midnight and clients are scored at six.
SCORED_AFTER = pd.Timedelta("6h")


class Pipeline:
    def __init__(self, settings: Settings):
        self.settings = settings
        root = settings.runs_dir
        self.feed = DailyFeed(settings.feed, settings.seed)
        self.store = FeatureStore(root / "store")
        self.log = OpsLog(root / "ops.db")
        self.registry = ModelRegistry(root / "models", settings.name)
        self.scorer = Scorer(self.store, self.registry, self.log)
        self.quarantine_dir = root / "quarantine"

    def init(self) -> int:
        """Load the labelled history and train the first production model."""
        for day in range(self.feed.first_day, 1):
            self._featurise(day, self._validate(self.feed.batch(day)))
            self._receive_labels(day)
        decision = self.retrain(day=0, last_labelled=0, trigger="first model")
        if decision["event"] != "promoted":
            raise RuntimeError(f"no first model: {decision['reason']}")
        return decision["version"]

    def next_day(self) -> int:
        """The day after the last one that ran to the end. A crashed day is due again."""
        return max((r["day"] for r in self.log.days() if not r["crashed"]), default=0) + 1

    def steps(self, day: int, corrected: bool = False) -> list[Step]:
        """The day's work as a DAG. Labels arrive for an older cohort, whatever today brings."""
        return [
            Step("ingest", lambda: self.feed.batch(day, corrected)),
            Step("validate", lambda batch: self._validate(batch, day), ("ingest",)),
            Step("features", lambda batch: self._featurise(day, batch), ("validate",)),
            Step("score", lambda built: self._score(day, built), ("features",)),
            Step("input_drift", self._input_drift, ("features",)),
            Step("score_drift", self._score_drift, ("score",)),
            Step("labels", lambda: self._receive_labels(day - self.settings.feed.label_delay_days)),
            Step("performance", self._performance, ("labels",)),
            Step(
                "retrain",
                lambda drift, live: self._maybe_retrain(day, drift, live),
                ("input_drift", "performance"),
            ),
        ]

    def run_day(
        self, day: int, corrected: bool = False, wrap: Callable[[Step], Step] = lambda step: step
    ) -> dict[str, Any]:
        """Run or replay one day and store its record.

        `wrap` lets an orchestrator run each step as one of its own tasks (flows/prefect_daily.py).

        A rejected batch is an expected outcome and is recorded. Any other failure is recorded too,
        then raised.
        """
        if not 1 <= day <= self.feed.last_day:
            raise EndOfFeed(f"live days are 1 to {self.feed.last_day}, not {day}")
        serving = self.registry.production()
        results = run_steps([wrap(step) for step in self.steps(day, corrected)])
        crashes = [
            r.error
            for r in results.values()
            if r.error and not isinstance(r.error, validation.BatchRejected)
        ]
        record = {
            "day": day,
            "crashed": bool(crashes),
            "date": f"{self.feed.date(day):%Y-%m-%d}",
            "model_version": serving,
            "steps": {r.name: r.status for r in results.values()},
            "seconds": {r.name: round(r.seconds, 3) for r in results.values()},
            "errors": {r.name: str(r.error) for r in results.values() if r.error},
            "scored": _output(results["score"], len),
            "input_drift": results["input_drift"].output,
            "score_drift": results["score_drift"].output,
            "performance": results["performance"].output,
            "decision": results["retrain"].output,
        }
        self.log.save_day(day, record)
        if crashes:
            raise crashes[0]
        return record

    def retrain(self, day: int, last_labelled: int, trigger: str) -> dict[str, Any]:
        """Train a challenger, let the gate judge it, promote it if it wins, record the decision."""
        config = training_config(
            self.settings, self.settings.runs_dir / "store", self.log.path, last_labelled
        )
        result, rows = train(config)
        version = self.registry.save(result, rows)
        held_out = rows.dropna(subset="score")
        champion = self.registry.production() if self.registry.has_production() else None
        champion_scores = None
        if champion is not None:
            unlabelled = held_out.drop(columns=["score", "defaulted"])
            champion_scores = self.registry.load(champion).score(unlabelled)["score"].to_numpy()
        verdict = judge(
            held_out["defaulted"], held_out["score"].to_numpy(), champion_scores, self.settings.gate
        )
        if verdict.promote:
            self.registry.promote(version)
        decision = {
            "day": day,
            "event": "promoted" if verdict.promote else "rejected",
            "version": version,
            "from": champion,
            "trigger": trigger,
            "reason": verdict.reason,
            "challenger_auc": verdict.challenger_auc,
            "champion_auc": verdict.champion_auc,
            "win_rate": verdict.win_rate,
            "test_rows": verdict.rows,
        }
        self.registry.record(decision)
        if self.settings.mlflow:
            try:
                log_to_mlflow(result.metrics, self.registry.folder(version))
            except Exception as e:
                # The registry already holds the run; tracking must not hold up the pipeline.
                warnings.warn(f"v{version} was not logged to MLflow: {e}", stacklevel=2)
        return decision

    def _validate(self, batch: pd.DataFrame, day: int | None = None) -> pd.DataFrame:
        try:
            return validation.validate(batch, self.settings.feed.rows_per_day)
        except validation.BatchRejected as e:
            if day is not None:
                label = f"{self.feed.date(day):%Y-%m-%d}"
                validation.quarantine(batch, e.reasons, self.quarantine_dir, label)
            raise

    def _featurise(self, day: int, batch: pd.DataFrame) -> pd.DataFrame:
        built = features.build(batch)
        self.store.write(built, self.feed.date(day))
        return built

    def _score(self, day: int, built: pd.DataFrame) -> pd.DataFrame:
        return self.scorer.score_day(day, built, self.feed.date(day))

    def _input_drift(self, built: pd.DataFrame) -> dict[str, Any]:
        reference = self.registry.reference(self.registry.production())
        return monitoring.input_drift(reference, built, self.settings.monitoring)

    def _score_drift(self, scored: pd.DataFrame) -> float:
        reference = self.registry.reference(self.registry.production())
        return monitoring.score_drift(reference, scored["score"])

    def _receive_labels(self, cohort: int) -> int:
        self.log.add_labels(cohort, self.feed.date(cohort) + SCORED_AFTER, self.feed.labels(cohort))
        return cohort

    def _performance(self, cohort: int) -> dict[str, Any] | None:
        config = self.settings.monitoring
        version = self.registry.production()
        # Only this model's own predictions count, or a new model inherits the old one's failures.
        known = self.log.outcomes(1, cohort)
        known = known[known["model_version"] == version]
        days = sorted(known["day"].unique())[-config.auc_days :]
        if len(days) < config.auc_days:
            return None
        expected = monitoring.auc(self.registry.reference(version).dropna(subset="score"))
        return monitoring.live_performance(known[known["day"].isin(days)], expected, config)

    def _maybe_retrain(
        self, day: int, drift: dict[str, Any], live: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        triggers = []
        if drift["alarm"]:
            triggers.append(f"PSI {drift['score']:.2f} on {drift['feature']}")
        if live and live["alarm"]:
            triggers.append(f"live ROC AUC {live['auc']:.3f}, expected {live['expected_auc']:.3f}")
        attempts = [d["day"] for d in self.registry.decisions() if d["event"] != "rollback"]
        waiting = day - max(attempts, default=-self.settings.monitoring.cooldown_days)
        if not triggers or waiting < self.settings.monitoring.cooldown_days:
            return None
        last_labelled = day - self.settings.feed.label_delay_days
        return self.retrain(day, last_labelled, " and ".join(triggers))


def _output(result: StepResult, summarise: Any) -> Any:
    return None if result.output is None else summarise(result.output)
