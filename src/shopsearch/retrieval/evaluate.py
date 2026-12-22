"""Score retrieval runs on one split: Recall@k (E, and E+S) and funnel nDCG@10 of retrieval order.

    python -m shopsearch.retrieval.evaluate --split val --runs bm25 dense_bge hybrid

Every metric is a mean over queries with a 95% bootstrap CI. Each run is also compared with the
first run (the baseline) on the same queries: paired bootstrap CI of the difference and a
randomization-test p-value.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import polars as pl

from shopsearch.data import load_split
from shopsearch.metrics import ndcg_per_query, recall_per_query
from shopsearch.retrieval.common import load_run
from shopsearch.stats import bootstrap_ci, paired_bootstrap, randomization_test

METRICS = (
    ("R@100 E", 100, ("E",)),
    ("R@500 E", 500, ("E",)),
    ("R@100 E+S", 100, ("E", "S")),
    ("R@1000 E", 1000, ("E",)),
)


def per_query_scores(run: pl.DataFrame, qrels: pl.DataFrame) -> dict[str, np.ndarray]:
    """name -> per-query values aligned on qrels' sorted query_ids (NaN = undefined)."""
    out = {}
    for name, k, rel in METRICS:
        r = recall_per_query(run, qrels, k=k, relevant=rel)
        out[name] = r["recall"].fill_null(np.nan).to_numpy()
    out["nDCG@10"] = ndcg_per_query(run, qrels, k=10)["ndcg"].to_numpy()
    return out


def evaluate_runs(
    names: list[str], split: str, locale: str = "us", allow_test: bool = False
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Returns (absolute table, difference-vs-first table)."""
    _, qrels = load_split(split, locale, allow_test=allow_test)
    scores = {n: per_query_scores(load_run(n, split, locale), qrels) for n in names}
    metric_names = list(next(iter(scores.values())).keys())
    rows, diffs = [], []
    base = names[0]
    for n in names:
        rows.append({"run": n, **{m: bootstrap_ci(scores[n][m]).fmt() for m in metric_names}})
        if n == base:
            continue
        for m in ("R@100 E", "R@500 E", "nDCG@10"):
            a, b = scores[base][m], scores[n][m]
            diffs.append(
                {
                    "run": n,
                    "metric": m,
                    f"minus {base} [95% CI]": paired_bootstrap(a, b).fmt(),
                    "p": f"{randomization_test(a, b):.4f}",
                }
            )
    return pl.DataFrame(rows), pl.DataFrame(diffs)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Evaluate retrieval runs")
    p.add_argument("--locale", default="us")
    p.add_argument("--split", default="val", choices=["train", "val"])
    p.add_argument("--runs", nargs="+", required=True)
    args = p.parse_args(argv)
    from shopsearch.data import to_markdown

    table, diffs = evaluate_runs(args.runs, args.split, args.locale)
    print(to_markdown(table))
    if diffs.height:
        print()
        print(to_markdown(diffs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
