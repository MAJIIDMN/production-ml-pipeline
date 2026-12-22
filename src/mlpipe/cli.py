"""Command line entry point: `mlpipe --help`."""

from __future__ import annotations

from pathlib import Path

import typer

from mlpipe import source

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
RAW = Path("data/raw/credit.csv")
SAMPLE = Path("data/sample/credit.csv")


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
