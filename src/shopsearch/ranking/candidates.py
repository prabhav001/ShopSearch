"""The candidate set every ranker re-orders: RRF of BM25 top-200 and dense top-200, cut to 100.

The same depth is used for training data, offline evaluation and the service, so rank features
mean the same thing everywhere: a product outside a retriever's top 200 gets rank 201.
"""

from __future__ import annotations

import polars as pl

from shopsearch.retrieval.common import load_run
from shopsearch.retrieval.fusion import RRF_K

DEPTH = 200  # per-retriever list depth
N_CANDIDATES = 100  # products passed to the ranker
RANK_MISSING = DEPTH + 1


def fuse_lists(bm25: pl.DataFrame, dense: pl.DataFrame, n: int = N_CANDIDATES) -> pl.DataFrame:
    """bm25 / dense: query_id, product_id, rank (each cut to DEPTH). Returns the candidate frame:
    query_id, product_id, rank_bm25, rank_dense, rank_rrf, rrf_score."""
    b = bm25.filter(pl.col("rank") <= DEPTH).select(
        "query_id", "product_id", pl.col("rank").alias("rank_bm25")
    )
    d = dense.filter(pl.col("rank") <= DEPTH).select(
        "query_id", "product_id", pl.col("rank").alias("rank_dense")
    )
    both = b.join(d, on=["query_id", "product_id"], how="full", coalesce=True)
    rrf = (1.0 / (RRF_K + pl.col("rank_bm25"))).fill_null(0.0) + (
        1.0 / (RRF_K + pl.col("rank_dense"))
    ).fill_null(0.0)
    return (
        both.with_columns(rrf.alias("rrf_score"))
        .sort(["query_id", "rrf_score", "product_id"], descending=[False, True, False])
        .with_columns(
            pl.int_range(1, pl.len() + 1).over("query_id").cast(pl.Int32).alias("rank_rrf")
        )
        .filter(pl.col("rank_rrf") <= n)
        .with_columns(
            pl.col("rank_bm25").fill_null(RANK_MISSING).cast(pl.Int32),
            pl.col("rank_dense").fill_null(RANK_MISSING).cast(pl.Int32),
        )
        .select("query_id", "product_id", "rank_bm25", "rank_dense", "rank_rrf", "rrf_score")
    )


def candidates(split: str, dense_name: str, locale: str = "us") -> pl.DataFrame:
    return fuse_lists(
        load_run("bm25", split, locale, k=DEPTH), load_run(dense_name, split, locale, k=DEPTH)
    )


def with_judged(cands: pl.DataFrame, qrels: pl.DataFrame) -> pl.DataFrame:
    """Candidates plus every judged product (Task 1 protocol and training need both).

    Adds ``esci_label`` (null = unjudged), ``is_candidate``; judged products outside the
    candidate set get rank RANK_MISSING in every list.
    """
    j = qrels.select("query_id", "product_id", "esci_label")
    out = cands.join(j, on=["query_id", "product_id"], how="full", coalesce=True)
    return out.with_columns(
        pl.col("rank_rrf").is_not_null().alias("is_candidate"),
        pl.col("rank_bm25").fill_null(RANK_MISSING),
        pl.col("rank_dense").fill_null(RANK_MISSING),
        pl.col("rank_rrf").fill_null(RANK_MISSING),
        pl.col("rrf_score").fill_null(0.0),
    ).sort("query_id", "product_id")
