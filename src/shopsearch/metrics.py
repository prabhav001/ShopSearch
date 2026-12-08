"""Ranking metrics with ESCI graded gains.

Two nDCG protocols are used in this project and they are NOT comparable:

* Task-1 protocol (``ndcg`` with ``k=None`` on a run that re-orders only the judged products of
  each query). This is how the ESCI paper and the KDD Cup 2022 leaderboard score rankers: every
  query has ~20 judged products and the metric covers the whole list. Random order already scores
  high on it (see results/step1_sanity_us.md).
* Funnel protocol (``ndcg`` with ``k=10`` on a run retrieved from the whole corpus). Retrieved
  products that nobody judged get gain 0, so this is a lower bound on true quality.

Conventions follow trec_eval, which the official ESCI evaluation calls: linear gains, discount
1 / log2(rank + 1), and a query whose ideal DCG is 0 scores 0 (``on_empty="zero"``). Queries in
the qrels that are missing from the run score 0 as well (trec_eval ``-c``).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Literal

import numpy as np
import polars as pl

# KDD Cup 2022 Task 1 gains. Also the gains in esci-data ranking/train.py (esci_label2gain).
ESCI_GAINS: dict[str, float] = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}

# The gains the esci-data baseline evaluation actually applies: ranking/prepare_trec_eval_files.py
# maps E->4, S->2, C->3, I->1 and calls trec_eval with -m 'ndcg.1=0,2=0.01,3=0.1,4=1', which gives
# S a gain of 0.01 and C a gain of 0.1 (S and C swapped). The README's 0.83 baseline nDCG was
# produced by that script. Use this mapping only to compare against that number.
ESCI_GAINS_REPO_TREC_EVAL: dict[str, float] = {"E": 1.0, "S": 0.01, "C": 0.1, "I": 0.0}

OnEmpty = Literal["zero", "nan"]


# ---------------------------------------------------------------------------------------------
# Reference implementation on plain arrays (used by tests and for single queries)
# ---------------------------------------------------------------------------------------------


def dcg(gains: Iterable[float], k: int | None = None) -> float:
    """DCG of gains given in rank order: sum_i gain_i / log2(i + 1), i = 1..k."""
    g = np.asarray(list(gains), dtype=float)
    if k is not None:
        g = g[:k]
    if g.size == 0:
        return 0.0
    return float(g @ (1.0 / np.log2(np.arange(2, g.size + 2))))


def ndcg(
    ranked_gains: Iterable[float],
    judged_gains: Iterable[float],
    k: int | None = None,
    on_empty: OnEmpty = "zero",
) -> float:
    """nDCG@k for one query.

    ranked_gains: gains of the returned list in rank order (unjudged products: 0).
    judged_gains: gains of all judged products of the query; the ideal ranking is built from them,
        so a retriever that misses relevant products is penalised.
    """
    ideal = dcg(sorted(judged_gains, reverse=True), k)
    if ideal == 0.0:
        return 0.0 if on_empty == "zero" else float("nan")
    return dcg(ranked_gains, k) / ideal


# ---------------------------------------------------------------------------------------------
# Vectorised evaluation of whole runs with Polars
# ---------------------------------------------------------------------------------------------


def qrels_with_gains(qrels: pl.DataFrame, gains: Mapping[str, float] = ESCI_GAINS) -> pl.DataFrame:
    """Add a ``gain`` column from ``esci_label``."""
    return qrels.with_columns(
        pl.col("esci_label").replace_strict(dict(gains), return_dtype=pl.Float64).alias("gain")
    )


def rank_run(run: pl.DataFrame) -> pl.DataFrame:
    """Turn (query_id, product_id, score) into (query_id, product_id, rank), rank 1 = best.

    Ties are broken by product_id so that results never depend on row order.
    """
    return (
        run.sort(["query_id", "score", "product_id"], descending=[False, True, False])
        .with_columns(pl.int_range(1, pl.len() + 1).over("query_id").alias("rank"))
        .select("query_id", "product_id", "rank")
    )


def ndcg_per_query(
    run: pl.DataFrame,
    qrels: pl.DataFrame,
    k: int | None = None,
    gains: Mapping[str, float] = ESCI_GAINS,
    on_empty: OnEmpty = "zero",
) -> pl.DataFrame:
    """nDCG@k for every query in ``qrels``.

    run: query_id, product_id and either ``rank`` (1 = best) or ``score`` (higher = better).
    qrels: query_id, product_id, esci_label. Every query in qrels gets a row.
    Returns query_id, ndcg.
    """
    if "rank" not in run.columns:
        run = rank_run(run)
    q = qrels_with_gains(qrels.select("query_id", "product_id", "esci_label"), gains)
    disc = 1.0 / (pl.col("rank") + 1).log(base=2)

    top = run if k is None else run.filter(pl.col("rank") <= k)
    dcg_q = (
        top.join(q, on=["query_id", "product_id"], how="left")
        .group_by("query_id")
        .agg((pl.col("gain").fill_null(0.0) * disc).sum().alias("dcg"))
    )
    ideal = q.sort(["query_id", "gain"], descending=[False, True]).with_columns(
        pl.int_range(1, pl.len() + 1).over("query_id").alias("rank")
    )
    if k is not None:
        ideal = ideal.filter(pl.col("rank") <= k)
    idcg_q = ideal.group_by("query_id").agg((pl.col("gain") * disc).sum().alias("idcg"))

    empty_value = 0.0 if on_empty == "zero" else None
    return (
        idcg_q.join(dcg_q, on="query_id", how="left")
        .with_columns(
            pl.when(pl.col("idcg") > 0)
            .then(pl.col("dcg").fill_null(0.0) / pl.col("idcg"))
            .otherwise(pl.lit(empty_value, dtype=pl.Float64))
            .alias("ndcg")
        )
        .select("query_id", "ndcg")
        .sort("query_id")
    )


def recall_per_query(
    run: pl.DataFrame,
    qrels: pl.DataFrame,
    k: int,
    relevant: Iterable[str] = ("E",),
) -> pl.DataFrame:
    """Recall@k: share of a query's relevant judged products found in the run's top k.

    Queries with no relevant product get null (excluded from means); count them separately.
    Returns query_id, recall, n_relevant.
    """
    if "rank" not in run.columns:
        run = rank_run(run)
    rel = qrels.filter(pl.col("esci_label").is_in(list(relevant))).select("query_id", "product_id")
    n_rel = (
        qrels.select("query_id")
        .unique()
        .join(rel.group_by("query_id").len("n_relevant"), on="query_id", how="left")
        .with_columns(pl.col("n_relevant").fill_null(0))
    )
    hits = (
        run.filter(pl.col("rank") <= k)
        .join(rel, on=["query_id", "product_id"], how="semi")
        .group_by("query_id")
        .len("hits")
    )
    return (
        n_rel.join(hits, on="query_id", how="left")
        .with_columns(
            pl.when(pl.col("n_relevant") > 0)
            .then(pl.col("hits").fill_null(0) / pl.col("n_relevant"))
            .otherwise(None)
            .alias("recall")
        )
        .select("query_id", "recall", "n_relevant")
        .sort("query_id")
    )
