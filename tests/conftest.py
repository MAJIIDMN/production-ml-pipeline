from pathlib import Path

import pytest

from mlpipe.config import Settings, load_settings

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data/sample/credit.csv"


@pytest.fixture
def settings(tmp_path) -> Settings:
    """The committed sample scenario, writing to a temporary folder."""
    return load_settings(
        ROOT / "configs/sample.yaml",
        {"runs_dir": str(tmp_path / "run"), "feed": {"path": str(SAMPLE)}},
    )
