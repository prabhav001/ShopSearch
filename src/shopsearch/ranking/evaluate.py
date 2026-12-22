"""Score a ranker on both protocols from one frame of (query, product) scores.

* funnel: re-rank the 100 candidates of each query; nDCG@10 with unjudged = 0 (headline).
* task1: re-rank each query's judged products; nDCG over the whole list (published protocol).

Input frame: query_id, product_id, is_candidate, esci_label (null = unjudged), score.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from shopsearch.metrics import ndcg_per_query
from shopsearch.stats import bootstrap_ci, paired_bootstrap, randomization_test


def per_query(df: pl.DataFrame, qrels: pl.DataFrame) -> dict[str, np.ndarray]:
    funnel = df.filter(pl.col("is_candidate")).select("query_id", "product_id", "score")
    judged = df.filter(pl.col("esci_label").is_not_null()).select("query_id", "product_id", "score")
    return {
        "nDCG@10 funnel": ndcg_per_query(funnel, qrels, k=10)["ndcg"].to_numpy(),
        "nDCG Task 1": ndcg_per_query(judged, qrels, k=None)["ndcg"].to_numpy(),
        "nDCG@10 Task 1": ndcg_per_query(judged, qrels, k=10)["ndcg"].to_numpy(),
    }


def summarise(scores: dict[str, np.ndarray]) -> dict[str, str]:
    return {m: bootstrap_ci(v).fmt() for m, v in scores.items()}


def compare(base: dict[str, np.ndarray], system: dict[str, np.ndarray]) -> dict[str, str]:
    out = {}
    for m in base:
        out[m] = (
            f"{paired_bootstrap(base[m], system[m]).fmt()} p={randomization_test(base[m], system[m]):.4f}"
        )
    return out
