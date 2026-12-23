"""Version 2, item 5: a stacker on the cascade's top candidates ("tree + text + rank").

    python -m shopsearch.ranking.stacker --lgbm-features train_cf --context --k 20

The AMLC 2026 winners re-scored the pairs their trees were unsure about with a cross-encoder and
let a second LightGBM combine "tree + text + rank". Here: LambdaMART orders the 100 candidates,
the student scores LambdaMART's top ``k``, and a stacker LightGBM re-orders those ``k`` from
LambdaMART's score, the student's two head scores, both ranks, the score gaps to the query's
best, and query-type features (negation, brand, number, length), so it can learn where to trust
the student more. Products below ``k`` keep LambdaMART's order.

Everything the stacker trains on is out-of-sample: LambdaMART scores on train come from 5 folds
(each fold scored by a model that did not see it), and student scores come from queries the
student never trained on (the v1 stack slice, or the out-of-fold students of v2 item 5).
"""

from __future__ import annotations

import argparse
import sys

import lightgbm as lgb
import numpy as np
import polars as pl

from shopsearch.data import load_split, to_markdown
from shopsearch.paths import results_dir
from shopsearch.ranking import lambdamart as lm
from shopsearch.ranking.evaluate import per_query
from shopsearch.ranking.features import features_path
from shopsearch.retrieval.common import models_dir, runs_dir
from shopsearch.stats import bootstrap_ci, paired_bootstrap, randomization_test

N_FOLDS = 5
STACK_FEATURES = [
    "lg", "lg_rank", "lg_gap", "st_kd", "st_cls", "st_rank", "st_gap", "rank_rrf",
    "q_len", "q_has_negation", "q_has_brand", "q_has_num",
]  # fmt: skip
PARAMS = dict(
    objective="lambdarank", n_estimators=2000, learning_rate=0.03, num_leaves=15,
    min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    label_gain=lm.LABEL_GAIN, lambdarank_truncation_level=20, verbose=-1, n_jobs=16,
)  # fmt: skip


def oof_lgbm(train: pl.DataFrame, feats_extra: list[str], seed: int = 0) -> pl.DataFrame:
    """Out-of-fold LambdaMART scores for every row of train (5 folds by query)."""
    qids = np.sort(train["query_id"].unique().to_numpy())
    fold_of = dict(
        zip(
            qids.tolist(), np.random.default_rng(seed).permutation(len(qids)) % N_FOLDS, strict=True
        )
    )
    tr = train.with_columns(
        pl.col("query_id").replace_strict(fold_of, return_dtype=pl.Int64).alias("fold")
    )
    parts = []
    for f in range(N_FOLDS):
        model = lm.fit(tr.filter(pl.col("fold") != f), "judged", seed, feats_extra)
        held = tr.filter(pl.col("fold") == f)
        parts.append(
            lm.predict(model, held, feats_extra).select(
                "query_id", "product_id", pl.col("score").alias("lg")
            )
        )
        print(f"fold {f}: best iter {model.best_iteration_}", flush=True)
    return pl.concat(parts)


def stack_frame(df: pl.DataFrame, lg: pl.DataFrame, st: pl.DataFrame, k: int) -> pl.DataFrame:
    """df: features frame (query_id, product_id, is_candidate, esci_label, rank_rrf, q_* cols)."""
    d = (
        df.select(
            "query_id",
            "product_id",
            "is_candidate",
            "esci_label",
            "rank_rrf",
            "q_len",
            "q_has_negation",
            "q_has_brand",
            "q_has_num",
        )
        .join(lg, on=["query_id", "product_id"], how="left")
        .join(
            st.select(
                "query_id",
                "product_id",
                pl.col("student_kd").alias("st_kd"),
                pl.col("student_cls").alias("st_cls"),
            ),
            on=["query_id", "product_id"],
            how="left",
        )
    )
    cand = d.filter(pl.col("is_candidate")).with_columns(
        pl.col("lg").rank("ordinal", descending=True).over("query_id").alias("lg_rank")
    )
    top = cand.filter(pl.col("lg_rank") <= k).with_columns(
        (pl.col("lg") - pl.col("lg").max().over("query_id")).alias("lg_gap"),
        pl.col("st_kd").rank("ordinal", descending=True).over("query_id").alias("st_rank"),
        (pl.col("st_kd") - pl.col("st_kd").max().over("query_id")).alias("st_gap"),
    )
    return d.join(
        top.select("query_id", "product_id", "lg_rank", "lg_gap", "st_rank", "st_gap"),
        on=["query_id", "product_id"],
        how="left",
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Stacker on the cascade's top candidates (v2 item 5)")
    p.add_argument("--lgbm-features", default="train_cf")
    p.add_argument(
        "--context", action="store_true", help="LambdaMART with the item-6 context features"
    )
    p.add_argument(
        "--lgbm-dir", default="lgbm_cf_ctx", help="full-train LambdaMART (val scores) under models/"
    )
    p.add_argument(
        "--student", default="student_s0", help="student run name: <name>_train/_val parquet"
    )
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    train = pl.read_parquet(features_path(args.lgbm_features))
    val = pl.read_parquet(features_path("val"))
    extra: list[str] = []
    if args.context:
        from shopsearch.ranking.context import CONTEXT_FEATURES, add_context

        train, val = add_context(train, "train"), add_context(val, "val")
        extra = CONTEXT_FEATURES
    lg_train = oof_lgbm(train, extra, args.seed)
    lg_val = pl.read_parquet(
        models_dir() / args.lgbm_dir / f"val_scores_seed{args.seed}.parquet"
    ).select("query_id", "product_id", pl.col("score").alias("lg"))
    st_train = pl.read_parquet(runs_dir() / f"{args.student}_train.parquet")
    st_val = pl.read_parquet(runs_dir() / f"{args.student}_val.parquet")

    tr = stack_frame(train, lg_train, st_train, args.k)
    # Only queries whose student scores are out-of-sample, judged rows inside the top k.
    tr = tr.filter(
        pl.col("query_id").is_in(st_train["query_id"].unique().to_list())
        & pl.col("lg_rank").is_not_null()
        & pl.col("esci_label").is_not_null()
    )
    tr = tr.with_columns(
        pl.col("esci_label").replace_strict(lm.LABEL_INT, return_dtype=pl.Int32).alias("y")
    ).sort("query_id", "product_id")
    qids = np.sort(tr["query_id"].unique().to_numpy())
    es_ids = (
        np.random.default_rng(1).choice(qids, size=round(0.15 * qids.size), replace=False).tolist()
    )
    fit_d, es_d = (
        tr.filter(~pl.col("query_id").is_in(es_ids)),
        tr.filter(pl.col("query_id").is_in(es_ids)),
    )
    model = lgb.LGBMRanker(**PARAMS, random_state=args.seed)
    model.fit(
        fit_d.select(STACK_FEATURES).to_numpy(), fit_d["y"].to_numpy(), group=lm.groups(fit_d),
        eval_set=[(es_d.select(STACK_FEATURES).to_numpy(), es_d["y"].to_numpy())], eval_group=[lm.groups(es_d)],
        eval_at=[10], callbacks=[lgb.early_stopping(100, verbose=False)],
    )  # fmt: skip
    print(f"stacker: {qids.size:,} train queries, best iter {model.best_iteration_}")

    va = stack_frame(val, lg_val, st_val, args.k)
    top = va.filter(pl.col("lg_rank").is_not_null())
    top = top.with_columns(
        pl.Series(
            "stk",
            model.predict(
                top.select(STACK_FEATURES).to_numpy(), num_iteration=model.best_iteration_
            ),
        )
    )
    va = va.join(
        top.select("query_id", "product_id", "stk"), on=["query_id", "product_id"], how="left"
    )
    below = pl.col("lg") - pl.col("lg").max().over("query_id") - 100.0
    _, qrels = load_split("val")
    systems = {
        "LambdaMART": va.with_columns(pl.col("lg").alias("score")),
        f"cascade (student order on top {args.k})": va.with_columns(
            pl.when(pl.col("lg_rank").is_not_null())
            .then(pl.col("st_kd"))
            .otherwise(below)
            .alias("score")
        ),
        f"stacker on top {args.k}": va.with_columns(
            pl.when(pl.col("stk").is_not_null()).then(pl.col("stk")).otherwise(below).alias("score")
        ),
    }
    scores = {
        n: per_query(f.with_columns(pl.col("score").fill_null(-1e9)), qrels)
        for n, f in systems.items()
    }
    rows, base = [], scores["LambdaMART"]
    for n, s in scores.items():
        rows.append({
            "system": n,
            "nDCG@10 funnel": bootstrap_ci(s["nDCG@10 funnel"]).fmt(),
            "minus LambdaMART": f"{paired_bootstrap(base['nDCG@10 funnel'], s['nDCG@10 funnel']).fmt()} p={randomization_test(base['nDCG@10 funnel'], s['nDCG@10 funnel']):.4f}" if n != "LambdaMART" else "-",
        })  # fmt: skip
    imp = sorted(
        zip(STACK_FEATURES, model.booster_.feature_importance("gain"), strict=True),
        key=lambda t: -t[1],
    )
    md = [
        f"# Version 2, item 5: stacker on the cascade's top {args.k} (val)",
        "",
        f"LambdaMART: `{args.lgbm_dir}` (train scores out-of-fold, {N_FOLDS} folds); student: `{args.student}` "
        f"(train scores only on queries it never saw); stacker trained on {qids.size:,} such queries. "
        "Generated by `python -m shopsearch.ranking.stacker`.",
        "",
        to_markdown(pl.DataFrame(rows)),
        "",
        "Stacker feature importance (gain): "
        + ", ".join(f"{f} {g / sum(x for _, x in imp):.0%}" for f, g in imp),
        "",
    ]
    (results_dir() / f"v2_item5_stacker_{args.student}_us.md").write_text(
        "\n".join(md), encoding="utf-8"
    )
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
