"""Step 3c/4: quality of the served cascade on val - LambdaMART on 100, student on its top k.

    python -m shopsearch.ranking.cascade --k 20 --max-len 64 --device cpu

Re-scores only the top-k LambdaMART candidates of each val query with the student at the given
max_len (the student was trained at 128 tokens; serving may cut product text shorter), for each
of the 3 seeds (LambdaMART seed s with student seed s), and reports funnel nDCG@10 against
LambdaMART alone.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import polars as pl

from shopsearch.data import load_split
from shopsearch.ranking.crossenc import (
    PairData,
    PairModel,
    load_tokenizer,
    logits_to_scores,
    score_pairs,
)
from shopsearch.ranking.evaluate import per_query
from shopsearch.ranking.features import features_path
from shopsearch.ranking.student import student_dir
from shopsearch.retrieval.common import load_corpus, models_dir
from shopsearch.stats import bootstrap_ci, paired_bootstrap, randomization_test


def cascade_scores(lg: pl.DataFrame, top_scores: pl.DataFrame, k: int) -> pl.DataFrame:
    """lg: query_id, product_id, is_candidate, esci_label, lg. top_scores: query_id, product_id, st."""
    d = lg.join(top_scores, on=["query_id", "product_id"], how="left")
    rest = pl.col("lg") - pl.col("lg").max().over("query_id") - 2.0
    return d.with_columns(
        pl.when(pl.col("st").is_not_null()).then(pl.col("st")).otherwise(rest).alias("score")
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cascade quality on val")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--lgbm", default="lgbm_judged")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args(argv)
    queries, qrels = load_split("val")
    data = PairData(queries, load_corpus())
    base = pl.read_parquet(
        features_path("val"), columns=["query_id", "product_id", "is_candidate", "esci_label"]
    )
    lg_runs, cas_runs = [], []
    for s in args.seeds:
        lg = base.join(
            pl.read_parquet(models_dir() / args.lgbm / f"val_scores_seed{s}.parquet").select(
                "query_id", "product_id", pl.col("score").alias("lg")
            ),
            on=["query_id", "product_id"],
            how="left",
        )
        top = (
            lg.filter(pl.col("is_candidate"))
            .sort(["query_id", "lg"], descending=[False, True])
            .group_by("query_id", maintain_order=True)
            .head(args.k)
            .select("query_id", "product_id")
        )
        m, meta = PairModel.load(student_dir(s), device=args.device)
        tok = load_tokenizer(meta["base"])
        st = score_pairs(
            m, tok, data, top, max_len=args.max_len, batch_size=256, device=args.device
        )["kd"]
        top = top.with_columns(pl.Series("st", logits_to_scores(st)))
        lg_runs.append(
            per_query(lg.with_columns(pl.col("lg").alias("score")), qrels)["nDCG@10 funnel"]
        )
        cas_runs.append(per_query(cascade_scores(lg, top, args.k), qrels)["nDCG@10 funnel"])
        print(
            f"seed {s}: cascade {np.mean(cas_runs[-1]):.4f} lgbm {np.mean(lg_runs[-1]):.4f}",
            flush=True,
        )
    a, b = np.mean(lg_runs, axis=0), np.mean(cas_runs, axis=0)
    print(f"k={args.k} max_len={args.max_len}: cascade {bootstrap_ci(b).fmt()} vs {args.lgbm} {bootstrap_ci(a).fmt()}; "
          f"difference {paired_bootstrap(a, b).fmt()} p={randomization_test(a, b):.4f}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
