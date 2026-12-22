# /// script
# requires-python = ">=3.11"
# dependencies = ["evidently==0.7.23", "pandas<3", "pyarrow>=15"]
# ///
"""Evidently drift report for one day, against the rows a model version was built from.

Runs in its own environment because Evidently 0.7.23 does not import with pandas 3:

    uv run scripts/evidently_report.py runs/pipeline --version 1 --date 2025-01-21
"""

import argparse
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, help="run folder, e.g. runs/pipeline")
    parser.add_argument("--version", type=int, default=1, help="model version to compare with")
    parser.add_argument("--date", required=True, help="feature snapshot, e.g. 2025-01-21")
    args = parser.parse_args()

    model = next((args.run / "models").glob(f"*/v{args.version}/reference.parquet"))
    reference = pd.read_parquet(model)
    current = pd.read_parquet(args.run / f"store/offline/{args.date}T000000.parquet")
    columns = [c for c in current.columns if c not in ("client_id", "event_time")]
    result = Report([DataDriftPreset(method="psi", threshold=0.25)]).run(
        current[columns], reference[columns]
    )
    out = args.run / f"evidently-{args.date}-v{args.version}.html"
    result.save_html(str(out))
    drifted = result.dict()["metrics"][0]["value"]
    print(f"{drifted['count']:.0f} of {len(columns)} features drifted; wrote {out}")


if __name__ == "__main__":
    main()
