"""Step 2a: reciprocal rank fusion (RRF) of retrieval runs.

    python -m shopsearch.retrieval.fusion --runs bm25 dense_bge --name hybrid_bge

score(p) = sum over runs of 1 / (k + rank_run(p)), k = 60 (Cormack et al., 2009). A product
missing from a run gets nothing from it. RRF uses ranks only, so it needs no score calibration
between BM25 (unbounded) and cosine similarity.
"""

from __future__ import annotations

import argparse
import sys

import polars as pl

from shopsearch.retrieval.common import load_run, save_run

RRF_K = 60


def rrf(runs: list[pl.DataFrame], k: int = RRF_K, depth: int = 1000) -> pl.DataFrame:
    fused = (
        pl.concat([r.select("query_id", "product_id", "rank") for r in runs])
        .group_by("query_id", "product_id")
        .agg((1.0 / (k + pl.col("rank"))).sum().alias("score"))
        .sort(["query_id", "score", "product_id"], descending=[False, True, False])
        .with_columns(pl.int_range(1, pl.len() + 1).over("query_id").cast(pl.Int32).alias("rank"))
        .filter(pl.col("rank") <= depth)
    )
    return fused.with_columns(pl.col("score").cast(pl.Float32))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Reciprocal rank fusion of runs")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--locale", default="us")
    p.add_argument("--splits", nargs="+", default=["train", "val"])
    p.add_argument("--k", type=int, default=RRF_K)
    args = p.parse_args(argv)
    for split in args.splits:
        fused = rrf([load_run(n, split, args.locale) for n in args.runs], k=args.k)
        print(split, save_run(fused, args.name, split, args.locale))
    return 0


if __name__ == "__main__":
    sys.exit(main())
