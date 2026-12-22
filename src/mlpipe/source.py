"""The public dataset: download with a hash check, readable column names, and the CI sample."""

from __future__ import annotations

import hashlib
import io
import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/350/data.csv"
SHA256 = "45bcf4df62ff2e237a74eb155cabfb4bbbc171219a0637daef44fdad07503dd0"
MONTHS = range(1, 7)

# Month 1 is the latest statement before the decision, month 6 the oldest.
COLUMNS = {
    "ID": "client_id",
    "X1": "credit_limit",
    "X2": "sex",
    "X3": "education",
    "X4": "marriage",
    "X5": "age",
    **{f"X{5 + m}": f"delay_{m}" for m in MONTHS},
    **{f"X{11 + m}": f"bill_{m}" for m in MONTHS},
    **{f"X{17 + m}": f"paid_{m}" for m in MONTHS},
    "Y": "defaulted",
}


class DownloadError(RuntimeError):
    """The downloaded file is not the one this project was built on."""


def fetch(path: Path, url: str = URL, sha256: str = SHA256) -> Path:
    """Download the dataset unless a verified copy is already at `path`."""
    path = Path(path)
    if path.exists() and _digest(path.read_bytes()) == sha256:
        return path
    with urllib.request.urlopen(url, timeout=60) as response:
        body = response.read()
    if (found := _digest(body)) != sha256:
        raise DownloadError(f"{url} has sha256 {found}, expected {sha256}; nothing was written")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    partial.write_bytes(body)
    partial.replace(path)
    return path


def _digest(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def read(path: Path) -> pd.DataFrame:
    """Read a CSV in the UCI layout and give its columns readable names."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist; run `make data` first")
    frame = pd.read_csv(path)
    if missing := [c for c in COLUMNS if c not in frame.columns]:
        raise ValueError(f"{path} lacks the UCI columns {missing}")
    return frame[list(COLUMNS)].rename(columns=COLUMNS)


def write_sample(source: Path, target: Path, rows: int, seed: int = 0) -> None:
    """Write a random sample of clients in the original layout, for offline runs and CI."""
    frame = pd.read_csv(source).sample(rows, random_state=seed).sort_values("ID")
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False, lineterminator="\n")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(buffer.getvalue())
