"""The shipped real datasets (plan section 9; chapter 7's quarter of birth, chapter 10's CDC table).

A file is read only after its SHA-256 matches the checksum that its folder's LICENSE.md gives for it: the first 64
hex digits in backticks on the line that names the file in backticks. A mismatch raises, so an example never reads a
changed or truncated copy and prints its numbers as the book's. Nothing here reads the network.
"""
import hashlib
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]  # the examples folder: examples/lib/datasets.py -> examples
DATA = ROOT / "data"
_HEX_IN_BACKTICKS = re.compile(r"`([0-9a-f]{64})`")


class ChecksumError(RuntimeError):
    """A data file is missing from its LICENSE.md, or its bytes do not match the checksum there."""


def expected_sha256(dataset, filename):
    """The SHA-256 that DATA/dataset/LICENSE.md gives for `filename` (the first hex digest on its line)."""
    text = (DATA / dataset / "LICENSE.md").read_text(encoding="utf-8")
    for line in text.splitlines():
        if f"`{filename}`" in line:
            match = _HEX_IN_BACKTICKS.search(line)
            if match:
                return match.group(1)
    raise ChecksumError(f"{dataset}/LICENSE.md gives no SHA-256 for {filename}")


def sha256_of(path):
    """The SHA-256 hex digest of a file's bytes, read in chunks so a large file is never held in memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checked_path(dataset, filename):
    """The path of a shipped file, after its bytes match the checksum in its LICENSE.md. Raises ChecksumError if not."""
    path = DATA / dataset / filename
    expected = expected_sha256(dataset, filename)
    actual = sha256_of(path)
    if actual != expected:
        raise ChecksumError(f"{dataset}/{filename}: SHA-256 {actual} does not match the LICENSE.md value {expected}")
    return path


def load_table(dataset, filename, columns=None):
    """A shipped table as a pandas DataFrame: Parquet or CSV, read only after the checksum passes.

    `columns` (optional) limits what is read, so an example names the columns it uses."""
    path = checked_path(dataset, filename)
    if filename.endswith(".parquet"):
        return pd.read_parquet(path, columns=columns)
    if filename.endswith(".csv"):
        return pd.read_csv(path, usecols=columns)
    raise ValueError(f"no reader for {filename}: expected a .parquet or .csv file")


def load_quarter_of_birth():
    """The Angrist and Krueger (1991) extract: 329,509 census rows of the 1930 to 1939 cohorts, with log_weekly_wage,
    education (years), year_of_birth (30 to 39) and quarter_of_birth (1 to 4). The file has no sex variable, so the
    rows are not described as men."""
    return load_table("quarter-of-birth", "qob_1930_1939.parquet")


def quarter_of_birth_arrays():
    """The shipped census extract as arrays (chapter 7): log weekly wage, years of schooling (the endogenous regressor),
    year and quarter of birth, and the cluster cell (birth year by quarter, 40 clusters). Returns (y, educ, year,
    quarter, cell)."""
    df = load_quarter_of_birth()
    year = df["year_of_birth"].to_numpy(dtype=int)
    quarter = df["quarter_of_birth"].to_numpy(dtype=int)
    return (df["log_weekly_wage"].to_numpy(dtype=float), df["education"].to_numpy(dtype=float), year, quarter,
            year * 10 + quarter)
