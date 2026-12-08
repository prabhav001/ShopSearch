"""Where data, runs and result tables live.

Data and runs stay out of git (see .gitignore). Only small tables in ``results/`` are committed.
Set ``SHOPSEARCH_DATA`` to keep the 1.2 GB of raw files somewhere other than ``./data``.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    return Path(os.environ.get("SHOPSEARCH_DATA", REPO_ROOT / "data"))


def raw_dir() -> Path:
    return data_dir() / "raw"


def processed_dir(locale: str = "us") -> Path:
    return data_dir() / "processed" / locale


def results_dir() -> Path:
    return REPO_ROOT / "results"
