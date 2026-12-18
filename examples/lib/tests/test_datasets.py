"""The dataset loader reads a shipped file only when its SHA-256 matches its LICENSE.md, and refuses anything else."""
import shutil

import lib  # noqa: F401
import numpy as np
import pytest

from lib import datasets
from lib.datasets import ChecksumError, checked_path, expected_sha256, load_quarter_of_birth, load_table

QOB_SHA = "666de60ccf96db591c05fce74c1e0d11a66dc474a6322e26b6799366cce9a0cf"


def test_license_gives_the_checksum_of_the_quarter_of_birth_file():
    assert expected_sha256("quarter-of-birth", "qob_1930_1939.parquet") == QOB_SHA


def test_the_shipped_quarter_of_birth_file_passes_its_checksum():
    path = checked_path("quarter-of-birth", "qob_1930_1939.parquet")
    assert path.name == "qob_1930_1939.parquet"


def test_quarter_of_birth_loads_with_its_documented_shape_and_columns():
    df = load_quarter_of_birth()
    assert len(df) == 329_509
    assert list(df.columns) == ["log_weekly_wage", "education", "year_of_birth", "quarter_of_birth"]
    assert set(df["quarter_of_birth"].unique()) == {1, 2, 3, 4}
    assert df["year_of_birth"].min() == 30 and df["year_of_birth"].max() == 39


def test_cdc_csv_loads_after_its_checksum_passes():
    df = load_table("cdc-tobacco", "cig_sales_state_year.csv", columns=["state", "year"])
    assert len(df) == 2_550
    assert list(df.columns) == ["state", "year"]


def test_a_changed_file_is_refused(tmp_path, monkeypatch):
    folder = tmp_path / "quarter-of-birth"
    folder.mkdir()
    shutil.copy(datasets.DATA / "quarter-of-birth" / "LICENSE.md", folder / "LICENSE.md")
    (folder / "qob_1930_1939.parquet").write_bytes(b"not the extract")
    monkeypatch.setattr(datasets, "DATA", tmp_path)
    with pytest.raises(ChecksumError):
        checked_path("quarter-of-birth", "qob_1930_1939.parquet")


def test_a_file_the_licence_does_not_name_is_refused(tmp_path, monkeypatch):
    folder = tmp_path / "quarter-of-birth"
    folder.mkdir()
    shutil.copy(datasets.DATA / "quarter-of-birth" / "LICENSE.md", folder / "LICENSE.md")
    (folder / "other.parquet").write_bytes(b"x")
    monkeypatch.setattr(datasets, "DATA", tmp_path)
    with pytest.raises(ChecksumError):
        checked_path("quarter-of-birth", "other.parquet")



def test_quarter_of_birth_arrays_match_the_extract_and_the_cell_codes(monkeypatch):
    import pandas as pd

    df = pd.DataFrame({"log_weekly_wage": [5.1, 5.2, 5.3], "education": [10.0, 12.0, 14.0],
                       "year_of_birth": [1930, 1931, 1931], "quarter_of_birth": [1, 3, 4]})
    monkeypatch.setattr(datasets, "load_quarter_of_birth", lambda: df)
    y, educ, year, quarter, cell = datasets.quarter_of_birth_arrays()
    assert y.tolist() == [5.1, 5.2, 5.3] and educ.tolist() == [10.0, 12.0, 14.0]
    assert year.tolist() == [1930, 1931, 1931] and quarter.tolist() == [1, 3, 4]
    assert cell.tolist() == [19301, 19313, 19314]
