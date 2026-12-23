"""Version 2, item 2: a cheap learned candidate filter (the AMLC 2026 winners' shortlist idea).

    SHOPSEARCH_STAGE=v2 python -m shopsearch.ranking.filter --dense dense_ft_x_s0 --pool 500 --keep 100

The miss audit (D31) found that most missed exact products are already between ranks 100 and
1,000. Full ranking features for 500 candidates would cost ~55 ms on CPU, so a small LightGBM
re-orders the top ``pool`` RRF candidates using only signals the retrievers already produced
(ranks and scores of both lists, the RRF score, query length), and the ``keep`` best go on to
the full features and the ranker. Trained with lambdarank on judged train pairs (E weighted
most), early stopping on a slice of train; val is used only to compare Recall@keep with plain
RRF.
"""

from __future__ import annotations

import argparse
import json
import sys

import lightgbm as lgb
import numpy as np
import polars as pl

from shopsearch.data import load_split, to_markdown
from shopsearch.metrics import recall_per_query
from shopsearch.paths import results_dir
from shopsearch.retrieval.common import load_run, models_dir
from shopsearch.retrieval.fusion import RRF_K
from shopsearch.stats import bootstrap_ci, paired_bootstrap, randomization_test

LIST_DEPTH = 500
MISSING = LIST_DEPTH + 1
FEATURES = [
    "rank_bm25",
    "rank_dense",
    "score_bm25",
    "score_dense",
    "rrf_score",
    "rank_rrf",
    "in_both",
    "q_len",
]
LABEL_INT = {"E": 3, "S": 2, "C": 1, "I": 0}
PARAMS = dict(
    objective="lambdarank", n_estimators=1000, learning_rate=0.05, num_leaves=31,
    min_child_samples=50, label_gain=[0.0, 0.01, 0.1, 1.0], lambdarank_truncation_level=100,
    verbose=-1, n_jobs=16,
)  # fmt: skip


def pool_frame(split: str, dense: str, pool: int, queries: pl.DataFrame) -> pl.DataFrame:
    """Top `pool` RRF candidates of BM25 + dense (each list cut at LIST_DEPTH) with cheap features."""
    b = load_run("bm25", split, k=LIST_DEPTH).select(
        "query_id",
        "product_id",
        pl.col("rank").alias("rank_bm25"),
        pl.col("score").alias("score_bm25"),
    )
    d = load_run(dense, split, k=LIST_DEPTH).select(
        "query_id",
        "product_id",
        pl.col("rank").alias("rank_dense"),
        pl.col("score").alias("score_dense"),
    )
    both = b.join(d, on=["query_id", "product_id"], how="full", coalesce=True)
    rrf = (1.0 / (RRF_K + pl.col("rank_bm25"))).fill_null(0.0) + (
        1.0 / (RRF_K + pl.col("rank_dense"))
    ).fill_null(0.0)
    qlen = queries.select(
        "query_id", pl.col("query").str.split(" ").list.len().cast(pl.Float32).alias("q_len")
    )
    return (
        both.with_columns(
            rrf.alias("rrf_score"),
            (pl.col("rank_bm25").is_not_null() & pl.col("rank_dense").is_not_null())
            .cast(pl.Float32)
            .alias("in_both"),
        )
        .sort(["query_id", "rrf_score", "product_id"], descending=[False, True, False])
        .with_columns(pl.int_range(1, pl.len() + 1).over("query_id").alias("rank_rrf"))
        .filter(pl.col("rank_rrf") <= pool)
        .with_columns(
            pl.col("rank_bm25").fill_null(MISSING),
            pl.col("rank_dense").fill_null(MISSING),
            pl.col("score_bm25").fill_null(0.0),
            # a product outside the dense list scored below everything the list returned
            pl.col("score_dense").fill_null(pl.col("score_dense").min().over("query_id") - 0.05),
        )
        .join(qlen, on="query_id", how="left")
        .with_columns([pl.col(f).cast(pl.Float32) for f in FEATURES])
    )


POOL_QUERIES = 3000  # train queries whose whole pool the teacher labels (v2 item 2, D32)


def write_pool_sample(dense: str, pool: int, seed: int = 0) -> pl.DataFrame:
    """The pool pairs of POOL_QUERIES random train queries, for the teacher to score."""
    from shopsearch.retrieval.common import runs_dir

    tq, _ = load_split("train")
    pick = tq.sample(n=POOL_QUERIES, seed=seed)
    pairs = pool_frame("train", dense, pool, pick).select("query_id", "product_id")
    pairs = pairs.filter(pl.col("query_id").is_in(pick["query_id"].to_list())).sort(
        "query_id", "product_id"
    )
    pairs.write_parquet(runs_dir() / "filter_pool_train.parquet")
    print("pool sample", pairs.shape)
    return pairs


def recall_at(frame: pl.DataFrame, qrels: pl.DataFrame, score: str, k: int) -> np.ndarray:
    run = frame.select("query_id", "product_id", pl.col(score).alias("score"))
    return recall_per_query(run, qrels, k=k)["recall"].fill_null(np.nan).to_numpy()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Learned candidate filter (v2 item 2)")
    p.add_argument("--dense", default="dense_ft_x_s0")
    p.add_argument("--pool", type=int, default=500)
    p.add_argument("--keep", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--write-pool", action="store_true", help="write the pool sample for the teacher and stop"
    )
    p.add_argument(
        "--teacher",
        default=None,
        help="train on this teacher's scores of the pool sample (e.g. teacher_x)",
    )
    args = p.parse_args(argv)
    if args.write_pool:
        write_pool_sample(args.dense, args.pool, args.seed)
        return 0

    tq, tqrels = load_split("train")
    vq, vqrels = load_split("val")
    train = pool_frame("train", args.dense, args.pool, tq)
    val = pool_frame("val", args.dense, args.pool, vq)

    if args.teacher:
        # Teacher-labelled pool (D32): every pool candidate of the sampled queries gets a grade
        # from the teacher's expected gain (> 0.5 -> 3, > 0.1 -> 2, > 0.02 -> 1, else 0).
        from shopsearch.ranking.crossenc import CLASSES, logits_to_scores
        from shopsearch.retrieval.common import runs_dir

        t = pl.read_parquet(runs_dir() / f"{args.teacher}_filter_pool.parquet")
        g = logits_to_scores(t.select([f"logit_{c}" for c in CLASSES]).to_numpy())
        grade = np.select([g > 0.5, g > 0.1, g > 0.02], [3, 2, 1], 0).astype(np.int32)
        lab = t.select("query_id", "product_id").with_columns(pl.Series("y", grade))
    else:
        # Training rows: judged pairs inside the pool (labels known); unjudged pairs are not labels.
        lab = tqrels.select(
            "query_id",
            "product_id",
            pl.col("esci_label").replace_strict(LABEL_INT, return_dtype=pl.Int32).alias("y"),
        )
    tr = train.join(lab, on=["query_id", "product_id"], how="inner").sort("query_id", "product_id")
    qids = np.sort(tr["query_id"].unique().to_numpy())
    es_ids = (
        np.random.default_rng(0).choice(qids, size=round(0.1 * qids.size), replace=False).tolist()
    )
    fit, es = (
        tr.filter(~pl.col("query_id").is_in(es_ids)),
        tr.filter(pl.col("query_id").is_in(es_ids)),
    )

    def groups(d: pl.DataFrame) -> np.ndarray:
        return d.group_by("query_id", maintain_order=True).len()["len"].to_numpy()

    model = lgb.LGBMRanker(**PARAMS, random_state=args.seed)
    model.fit(
        fit.select(FEATURES).to_numpy(), fit["y"].to_numpy(), group=groups(fit),
        eval_set=[(es.select(FEATURES).to_numpy(), es["y"].to_numpy())], eval_group=[groups(es)],
        eval_at=[args.keep], callbacks=[lgb.early_stopping(100, verbose=False)],
    )  # fmt: skip
    out = models_dir() / "filter"
    out.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(
        str(out / f"seed{args.seed}.txt"), num_iteration=model.best_iteration_
    )
    (out / "meta.json").write_text(
        json.dumps(
            {
                "dense": args.dense,
                "pool": args.pool,
                "keep": args.keep,
                "features": FEATURES,
                "best_iter": model.best_iteration_,
            }
        )
    )

    val = val.with_columns(
        pl.Series(
            "filter_score",
            model.predict(val.select(FEATURES).to_numpy(), num_iteration=model.best_iteration_),
        ),
        (-pl.col("rank_rrf")).alias("rrf_order"),
    )
    rows, base = [], recall_at(val, vqrels, "rrf_order", args.keep)
    for name, col in (("RRF order", "rrf_order"), ("learned filter", "filter_score")):
        for k in (args.keep, 2 * args.keep):
            r = recall_at(val, vqrels, col, k)
            rows.append({"order": name, "k": k, "Recall@k E [95% CI]": bootstrap_ci(r).fmt()})
    filt = recall_at(val, vqrels, "filter_score", args.keep)
    diff = f"{paired_bootstrap(base, filt).fmt()}, p = {randomization_test(base, filt):.4f}"
    imp = sorted(
        zip(FEATURES, model.booster_.feature_importance("gain"), strict=True), key=lambda t: -t[1]
    )
    md = [
        f"# Version 2, item 2: learned candidate filter (val, pool {args.pool}, keep {args.keep}, labels: {args.teacher or 'judged pairs'})",
        "",
        f"Retrievers: BM25 + `{args.dense}`, each list cut at {LIST_DEPTH}; the pool is the top {args.pool} by RRF. "
        "Generated by `python -m shopsearch.ranking.filter`.",
        "",
        to_markdown(pl.DataFrame(rows)),
        "",
        f"Learned filter minus RRF order, Recall@{args.keep}: {diff}. Best iteration {model.best_iteration_}.",
        "",
        "Feature importance (gain): "
        + ", ".join(f"{f} {g / sum(g2 for _, g2 in imp):.0%}" for f, g in imp),
        "",
    ]
    tag = f"_{args.teacher}" if args.teacher else ""
    (results_dir() / f"v2_item2_filter{tag}_us.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
