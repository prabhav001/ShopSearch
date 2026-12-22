"""Inspect failure cases of the final system on test (Step 7).

    python -m shopsearch.failures --system "Hybrid + distilled student" --worst 40
    python -m shopsearch.failures --system "Hybrid + distilled student" --query-ids 123 456

For each query: the system's top 5 with labels, and every E product with its retrieval ranks
(201 = outside that retriever's top 200) and its rank after re-ranking (if it was a candidate).
"""

from __future__ import annotations

import argparse
import sys

import polars as pl

from shopsearch.data import load_split
from shopsearch.evaluate_final import ranker_frames
from shopsearch.ranking.features import features_path
from shopsearch.retrieval.common import load_corpus, runs_dir


def show(system: str, qids: list[int]) -> None:
    queries, qrels = load_split("test", allow_test=True)
    frame = ranker_frames()[system][0]
    feats = pl.read_parquet(
        features_path("test"),
        columns=["query_id", "product_id", "rank_bm25", "rank_dense", "rank_rrf"],
    )
    titles = load_corpus(columns=["product_id", "title", "brand"])
    qtext = dict(zip(queries["query_id"].to_list(), queries["query"].to_list(), strict=True))
    for q in qids:
        f = frame.filter(pl.col("query_id") == q)
        cand = (
            f.filter(pl.col("is_candidate"))
            .sort("score", descending=True)
            .with_columns(pl.int_range(1, pl.len() + 1).alias("final_rank"))
        )
        print(
            f"\n=== {q}: {qtext[q]!r}  (candidates {cand.height}, judged {f['esci_label'].is_not_null().sum()})"
        )
        top = cand.head(5).join(titles, on="product_id", how="left")
        for r in top.iter_rows(named=True):
            print(
                f"  top{r['final_rank']}: [{r['esci_label'] or '-'}] {r['product_id']} {(r['brand'] or '')[:20]!r} {(r['title'] or '')[:90]}"
            )
        e = qrels.filter((pl.col("query_id") == q) & (pl.col("esci_label") == "E")).select(
            "product_id"
        )
        e = (
            e.join(feats.filter(pl.col("query_id") == q), on="product_id", how="left")
            .join(cand.select("product_id", "final_rank"), on="product_id", how="left")
            .join(titles, on="product_id", how="left")
        )
        for r in e.head(6).iter_rows(named=True):
            print(
                f"  E: {r['product_id']} bm25={r['rank_bm25']} dense={r['rank_dense']} final={r['final_rank']} {(r['title'] or '')[:90]}"
            )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Failure cases on test")
    p.add_argument("--system", required=True)
    p.add_argument(
        "--worst", type=int, default=0, help="show the N lowest-nDCG queries with an E product"
    )
    p.add_argument("--query-ids", type=int, nargs="*", default=[])
    args = p.parse_args(argv)
    qids = list(args.query_ids)
    if args.worst:
        # A random sample (seed 0) of queries that have an E product but score nDCG@10 = 0.
        f = pl.read_parquet(runs_dir() / "failure_candidates_test.parquet").filter(
            (pl.col("n_E") > 0) & (pl.col("ndcg") == 0)
        )
        qids += f.sample(n=min(args.worst, f.height), seed=0)["query_id"].to_list()
    show(args.system, qids)
    return 0


if __name__ == "__main__":
    sys.exit(main())
