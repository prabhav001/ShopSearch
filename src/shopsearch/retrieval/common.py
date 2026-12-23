"""Shared pieces of Step 2: the corpus, run files and their layout on disk.

A *run* is a Polars frame with one row per retrieved product: query_id, product_id, score, rank
(rank 1 = best). Runs are written to ``runs/<locale>/<name>_<split>.parquet`` (never committed).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from shopsearch.paths import REPO_ROOT, processed_dir, stage


def runs_dir(locale: str = "us") -> Path:
    d = REPO_ROOT / "runs" / (f"{locale}_{stage()}" if stage() else locale)
    d.mkdir(parents=True, exist_ok=True)
    return d


def indexes_dir(locale: str = "us") -> Path:
    d = REPO_ROOT / "indexes" / locale
    d.mkdir(parents=True, exist_ok=True)
    return d


def models_dir() -> Path:
    d = REPO_ROOT / "models" / stage() if stage() else REPO_ROOT / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_corpus(locale: str = "us", columns: list[str] | None = None) -> pl.DataFrame:
    """Products sorted by product_id; row i is document i of every index."""
    cols = columns or ["product_id", "text"]
    return pl.read_parquet(processed_dir(locale) / "products.parquet", columns=cols)


def topk_to_run(
    query_ids: np.ndarray | list[int],
    doc_idx: np.ndarray,
    scores: np.ndarray,
    product_ids: np.ndarray,
) -> pl.DataFrame:
    """(n_queries, k) arrays of corpus row indices and scores -> run frame, ranks 1..k."""
    n, k = doc_idx.shape
    valid = doc_idx.reshape(-1) >= 0  # FAISS pads with -1 when fewer than k results exist
    return pl.DataFrame(
        {
            "query_id": np.repeat(np.asarray(query_ids, dtype=np.int64), k)[valid],
            "product_id": product_ids[doc_idx.reshape(-1)[valid]],
            "score": scores.reshape(-1)[valid].astype(np.float32),
            "rank": np.tile(np.arange(1, k + 1, dtype=np.int32), n)[valid],
        }
    )


def run_path(name: str, split: str, locale: str = "us") -> Path:
    return runs_dir(locale) / f"{name}_{split}.parquet"


def save_run(run: pl.DataFrame, name: str, split: str, locale: str = "us") -> Path:
    p = run_path(name, split, locale)
    run.write_parquet(p)
    return p


def load_run(name: str, split: str, locale: str = "us", k: int | None = None) -> pl.DataFrame:
    run = pl.read_parquet(run_path(name, split, locale))
    return run if k is None else run.filter(pl.col("rank") <= k)
