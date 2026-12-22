"""Command line entry point: `mlpipe --help`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import typer
import typer.core
from tabkit.config import parse_overrides

from mlpipe import source
from mlpipe.config import Settings, load_settings
from mlpipe.feed import EndOfFeed
from mlpipe.registry import NoProductionModel, NothingToRollBack
from mlpipe.source import DownloadError

# Mistakes the operator can fix: shown as one line. Anything else keeps its traceback.
EXPECTED = (EndOfFeed, FileNotFoundError, NoProductionModel, NothingToRollBack, DownloadError)


class _Commands(typer.core.TyperGroup):
    def invoke(self, ctx: Any) -> Any:
        try:
            return super().invoke(ctx)
        except EXPECTED as e:
            typer.echo(f"error: {e}", err=True)
            raise typer.Exit(2) from e


app = typer.Typer(cls=_Commands, no_args_is_help=True, add_completion=False, help=__doc__)
RAW = Path("data/raw/credit.csv")
SAMPLE = Path("data/sample/credit.csv")
CONFIG = typer.Option(Path("configs/pipeline.yaml"), "--config", "-c", help="Scenario to use.")
OVERRIDE = typer.Option(None, "--set", "-o", help="Override a setting: key.path=value.")


def _settings(config: Path, override: list[str] | None) -> Settings:
    return load_settings(config, parse_overrides(override))


def _pipeline(config: Path, override: list[str] | None):
    from mlpipe.daily import Pipeline

    return Pipeline(_settings(config, override))


@app.command()
def data(out: Path = typer.Option(RAW, help="Where to write the CSV.")) -> None:
    """Download the UCI credit default dataset (2.9 MB) and check its hash."""
    frame = source.read(source.fetch(out))
    typer.echo(f"{out}: {len(frame)} clients, {frame['defaulted'].mean():.1%} defaulted")


@app.command()
def sample(rows: int = typer.Option(4500, help="Clients to keep.")) -> None:
    """Rebuild the committed sample from the full dataset."""
    source.write_sample(RAW, SAMPLE, rows)
    typer.echo(f"{SAMPLE}: {rows} clients, {SAMPLE.stat().st_size / 1024:.0f} KB")


@app.command()
def simulate(
    days: int = typer.Option(60, help="Live days to replay."),
    config: Path = CONFIG,
    override: list[str] = OVERRIDE,
    out: Path = typer.Option(None, help="Also write the timeline here (default: the run folder)."),
) -> None:
    """Replay the feed from day 1 in a fresh run folder and write the timeline."""
    from mlpipe.simulate import phase_table, write
    from mlpipe.simulate import simulate as run

    settings = _settings(config, override)
    timeline, summary = run(settings, days, on_day=lambda r: typer.echo(_line(r)))
    write(timeline, summary, out or settings.runs_dir)
    typer.echo(f"\n{phase_table(summary)}")
    typer.echo(
        f"{days} days in {summary['seconds']} s; wrote {out or settings.runs_dir}/timeline.md"
    )


@app.command()
def init(config: Path = CONFIG, override: list[str] = OVERRIDE) -> None:
    """Load the labelled history and train the first production model."""
    pipeline = _pipeline(config, override)
    if pipeline.registry.has_production():
        typer.echo(f"already initialised: v{pipeline.registry.production()} is in production")
        return
    typer.echo(f"v{pipeline.init()} is in production")


@app.command()
def run_day(
    day: int = typer.Argument(None, help="Day to run or replay (default: the next one)."),
    corrected: bool = typer.Option(False, help="Ask the source for its corrected delivery."),
    config: Path = CONFIG,
    override: list[str] = OVERRIDE,
) -> None:
    """Run the next day, or replay an earlier one."""
    pipeline = _pipeline(config, override)
    record = pipeline.run_day(pipeline.next_day() if day is None else day, corrected)
    typer.echo(_line(record))
    if record["errors"]:
        typer.echo(json.dumps(record["errors"], indent=2))
        raise typer.Exit(1)


@app.command()
def score(
    clients: Path = typer.Argument(help="CSV with a client_id column."),
    out: Path = typer.Option(Path("runs/scores.csv"), help="Where to write the scores."),
    config: Path = CONFIG,
    override: list[str] = OVERRIDE,
) -> None:
    """Score a list of clients with the production model."""
    asked = pd.read_csv(clients)["client_id"].tolist()
    scored = _pipeline(config, override).scorer.score(asked)
    out.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(out, index=False)
    typer.echo(f"scored {len(scored)} of {len(asked)} clients; wrote {out}")


@app.command()
def history(config: Path = CONFIG, override: list[str] = OVERRIDE) -> None:
    """Every promotion, rejection and rollback, and the model in production now."""
    registry = _pipeline(config, override).registry
    for d in registry.decisions():
        cause = f" because of {d['trigger']}" if d.get("trigger") else ""
        typer.echo(f"day {d['day']}: v{d['version']} {d['event']}{cause}: {d['reason']}")
    typer.echo(f"in production: v{registry.production()}")


@app.command()
def rollback(
    reason: str = typer.Option(..., help="Kept in the decision log."),
    config: Path = CONFIG,
    override: list[str] = OVERRIDE,
) -> None:
    """Put the previous production model back. A running API picks it up on the next request."""
    pipeline = _pipeline(config, override)
    version = pipeline.registry.rollback(day=pipeline.next_day() - 1, reason=reason)
    typer.echo(f"v{version} is in production")


@app.command()
def reproduce(
    version: int = typer.Argument(help="Model version to rebuild."),
    config: Path = CONFIG,
    override: list[str] = OVERRIDE,
) -> None:
    """Retrain a saved version from its own config and check that data and scores are identical."""
    from mlpipe.training import train

    registry = _pipeline(config, override).registry
    bundle = registry.load(version)
    result, rows = train(bundle.config)
    checks: dict[str, bool] = {
        "data hash": result.metrics["data"]["hash"] == bundle.manifest["data_hash"],
        "held-out scores": rows["score"].equals(registry.reference(version)["score"]),
    }
    for name, same in checks.items():
        typer.echo(f"{name}: {'identical' if same else 'different'}")
    if not all(checks.values()):
        raise typer.Exit(1)


@app.command()
def serve(
    port: int = typer.Option(8000),
    host: str = typer.Option("127.0.0.1"),
    config: Path = CONFIG,
    override: list[str] = OVERRIDE,
) -> None:
    """Serve POST /predict with the production model."""
    import uvicorn

    from mlpipe.api import create_app

    uvicorn.run(create_app(_settings(config, override)), host=host, port=port, access_log=False)


@app.command()
def figure(
    timeline: Path = typer.Option(Path("reports/pipeline/timeline.csv")),
    out: Path = typer.Option(Path("docs/images/timeline.png")),
    config: Path = CONFIG,
    override: list[str] = OVERRIDE,
) -> None:
    """Redraw the README figure from a timeline."""
    from mlpipe.figures import draw_timeline

    alarm = _settings(config, override).monitoring.psi_alarm
    draw_timeline(pd.read_csv(timeline), alarm, out)
    typer.echo(f"wrote {out}")


def _line(record: dict[str, Any]) -> str:
    parts = [f"day {record['day']:>2}  v{record['model_version']}"]
    if drift := record["input_drift"]:
        parts.append(f"psi {drift['score']:.2f}{'!' if drift['alarm'] else ' '}")
    if live := record["performance"]:
        parts.append(f"auc {live['auc']:.3f}{'!' if live['alarm'] else ' '}")
    if record["steps"]["validate"] == "failed":
        parts.append("batch quarantined")
    if decision := record["decision"]:
        parts.append(f"v{decision['version']} {decision['event']}: {decision['reason']}")
    return "  ".join(parts)
