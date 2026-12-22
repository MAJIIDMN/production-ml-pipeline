"""Replays the feed end to end and measures what the pipeline could not know at the time.

The pipeline only sees delayed outcomes. The evaluation here uses every outcome in the feed, and
also scores each day with the first model, as if nobody had ever retrained.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd
from sklearn.metrics import roc_auc_score

from mlpipe.config import Settings
from mlpipe.daily import SCORED_AFTER, Pipeline
from mlpipe.feed import DailyFeed, EndOfFeed


def simulate(
    settings: Settings, days: int, on_day: Callable[[dict[str, Any]], None] = lambda record: None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run days 1 to `days` in a fresh run folder. Returns the timeline and its summary."""
    last = DailyFeed(settings.feed, settings.seed).last_day
    if not 1 <= days <= last:
        raise EndOfFeed(f"the feed has days 1 to {last}, not {days}")
    _clear(settings.runs_dir)
    started = perf_counter()
    pipeline = Pipeline(settings)
    pipeline.init()
    for day in range(1, days + 1):
        on_day(pipeline.run_day(day))
    timeline = evaluate(pipeline)
    summary = summarise(timeline, settings)
    summary["seconds"] = round(perf_counter() - started, 1)
    return timeline, summary


def _clear(runs_dir: Path) -> None:
    if not runs_dir.exists():
        return
    if any(runs_dir.iterdir()) and not (runs_dir / "ops.db").exists():
        raise FileExistsError(f"{runs_dir} was not written by this pipeline; not deleting it")
    shutil.rmtree(runs_dir)


def evaluate(pipeline: Pipeline) -> pd.DataFrame:
    """One row per day that was run: signals, actions, and ROC AUC against the full outcomes."""
    records = pipeline.log.days()
    truth = pd.concat(
        [
            pipeline.feed.labels(r["day"]).assign(
                day=r["day"], event_time=pipeline.feed.date(r["day"]) + SCORED_AFTER
            )
            for r in records
        ]
    )
    known = pipeline.store.as_of(truth)
    known["first_model"] = pipeline.registry.load(1).score(known)["score"].to_numpy()
    rows = []
    for r in records:
        day = r["day"]
        drift, live, decision = r["input_drift"] or {}, r["performance"] or {}, r["decision"] or {}
        served = pipeline.log.predictions(day).merge(known[known["day"] == day], on="client_id")
        rows.append(
            {
                "day": day,
                "drift_active": bool(
                    pipeline.settings.feed.drift and pipeline.settings.feed.drift.active(day)
                ),
                "model_version": r["model_version"],
                "scored": r["scored"] or 0,
                "psi": drift.get("score"),
                "psi_feature": drift.get("feature"),
                "psi_alarm": drift.get("alarm", False),
                "score_psi": r["score_drift"],
                "known_auc": live.get("auc"),
                "auc_alarm": live.get("alarm", False),
                "auc": _auc(served, "score"),
                "first_model_auc": _auc(served, "first_model"),
                "action": _action(r, decision),
            }
        )
    return pd.DataFrame(rows)


def _auc(rows: pd.DataFrame, score: str) -> float | None:
    if rows["defaulted"].nunique() < 2:
        return None
    return float(roc_auc_score(rows["defaulted"], rows[score]))


def _action(record: dict[str, Any], decision: dict[str, Any]) -> str:
    if record["steps"]["validate"] == "failed":
        return "batch quarantined"
    if decision:
        return f"v{decision['version']} {decision['event']}"
    return ""


def summarise(timeline: pd.DataFrame, settings: Settings) -> dict[str, Any]:
    """Phases (same model, same drift state) and how long detection and recovery took."""
    alarm = timeline["psi_alarm"] | timeline["auc_alarm"]
    changed = timeline[["drift_active", "model_version"]].ne(
        timeline[["drift_active", "model_version"]].shift()
    )
    phases = [
        {
            "days": f"{part['day'].iloc[0]}-{part['day'].iloc[-1]}",
            "drift": bool(part["drift_active"].iloc[0]),
            "model": f"v{part['model_version'].iloc[0]}",
            "auc": part["auc"].mean(),
            "first_model_auc": part["first_model_auc"].mean(),
            "median_psi": part["psi"].median(),
        }
        for _, part in timeline.groupby(changed.any(axis=1).cumsum())
    ]
    promoted = timeline.loc[timeline["action"].str.endswith("promoted"), "day"]
    out: dict[str, Any] = {
        "days": len(timeline),
        "clients_scored": int(timeline["scored"].sum()),
        "alarm_days_without_drift": int((alarm & ~timeline["drift_active"]).sum()),
        "max_psi_without_drift": timeline.loc[~timeline["drift_active"], "psi"].max(),
        "retrainings": int(timeline["action"].str.contains("promoted|rejected").sum()),
        "promoted_on_days": promoted.tolist(),
        "phases": phases,
    }
    drift = settings.feed.drift
    if drift and drift.from_day <= timeline["day"].max():
        during = timeline["day"] >= drift.from_day
        alarms = timeline.loc[alarm & during, "day"]
        out["drift_starts"] = drift.from_day
        out["first_alarm"] = int(alarms.iloc[0]) if len(alarms) else None
        after = promoted[promoted >= drift.from_day]
        out["first_promotion_after_drift"] = int(after.iloc[0]) if len(after) else None
    return out


def write(timeline: pd.DataFrame, summary: dict[str, Any], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    timeline.round(4).to_csv(folder / "timeline.csv", index=False, lineterminator="\n")
    # The run time differs between machines, so it stays out of the committed file.
    kept = {k: v for k, v in summary.items() if k != "seconds"}
    (folder / "summary.json").write_text(json.dumps(_rounded(kept), indent=2) + "\n")
    (folder / "timeline.md").write_text(render(timeline, summary))


def _rounded(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    return round(value, 4) if isinstance(value, float) else value


def phase_table(summary: dict[str, Any]) -> str:
    lines = [
        "| Days | Drift | Model | ROC AUC | First model, same days | Median PSI |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {p['days']} | {'yes' if p['drift'] else 'no'} | {p['model']} | {p['auc']:.3f} |"
        f" {p['first_model_auc']:.3f} | {p['median_psi']:.2f} |"
        for p in summary["phases"]
    ]
    return "\n".join(lines) + "\n"


def render(timeline: pd.DataFrame, summary: dict[str, Any]) -> str:
    def cell(value: Any, digits: int = 3) -> str:
        return "" if pd.isna(value) else f"{value:.{digits}f}"

    rows = [
        f"| {r.day} | {'yes' if r.drift_active else ''} | v{r.model_version} | {cell(r.psi, 2)}"
        f"{' (alarm)' if r.psi_alarm else ''} | {cell(r.score_psi, 2)} | {cell(r.known_auc)}"
        f"{' (alarm)' if r.auc_alarm else ''} | {cell(r.auc)} | {cell(r.first_model_auc)} |"
        f" {r.action} |"
        for r in timeline.itertuples()
    ]
    return "\n".join(
        [
            "# Timeline",
            "",
            "Mean daily ROC AUC per phase:",
            "",
            phase_table(summary),
            "`Known AUC` is what the pipeline could compute that day from outcomes that had arrived."
            " `AUC` uses every outcome of the day's clients, `First model` is v1 on the same clients.",
            "",
            "| Day | Drift | Model | Worst PSI | Score PSI | Known AUC | AUC | First model | Action |",
            "|---|---|---|---|---|---|---|---|---|",
            *rows,
            "",
        ]
    )
