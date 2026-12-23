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


def stage() -> str:
    """Experiment stage: "" for version 1, e.g. "v2" for version 2 (env SHOPSEARCH_STAGE).

    Runs, models and result tables of a stage live in their own folders, so a later stage never
    overwrites an earlier one; data and indexes are shared (index names carry their own version)."""
    return os.environ.get("SHOPSEARCH_STAGE", "")


def results_dir() -> Path:
    d = REPO_ROOT / "results" / stage() if stage() else REPO_ROOT / "results"
    d.mkdir(parents=True, exist_ok=True)
    return d
