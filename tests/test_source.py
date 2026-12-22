import hashlib

import pytest
from conftest import SAMPLE

from mlpipe import source


def test_fetch_refuses_a_file_with_the_wrong_hash(tmp_path):
    origin = tmp_path / "origin.csv"
    origin.write_text("not the dataset")
    target = tmp_path / "raw/credit.csv"
    with pytest.raises(source.DownloadError, match="nothing was written"):
        source.fetch(target, url=origin.as_uri())
    assert not target.exists()


def test_fetch_keeps_a_verified_copy_without_downloading(tmp_path):
    target = tmp_path / "credit.csv"
    target.write_text("data")
    digest = hashlib.sha256(b"data").hexdigest()
    assert source.fetch(target, url="file:///does-not-exist", sha256=digest) == target


def test_fetch_replaces_a_damaged_copy(tmp_path):
    origin, target = tmp_path / "origin.csv", tmp_path / "credit.csv"
    origin.write_text("data")
    target.write_text("dat")
    source.fetch(target, url=origin.as_uri(), sha256=hashlib.sha256(b"data").hexdigest())
    assert target.read_text() == "data"


def test_read_gives_columns_readable_names():
    frame = source.read(SAMPLE)
    assert list(frame.columns) == list(source.COLUMNS.values())
    assert len(frame) == 4500


def test_read_names_missing_columns(tmp_path):
    (tmp_path / "x.csv").write_text("ID,X1\n1,2\n")
    with pytest.raises(ValueError, match="lacks the UCI columns.*'Y'"):
        source.read(tmp_path / "x.csv")


def test_read_points_to_the_download_when_the_file_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="make data"):
        source.read(tmp_path / "none.csv")
