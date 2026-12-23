"""Step 3a: LambdaMART (LightGBM lambdarank) on the hand-built features.

    python -m shopsearch.ranking.lambdamart --rows judged --seeds 0 1 2

Labels E = 3, S = 2, C = 1, I = 0 (the guide), with ``label_gain`` set to the ESCI gains
(0, 0.01, 0.1, 1) so the lambdas weight swaps by the same gains nDCG is reported with.

Training rows (``--rows``):

* ``judged``: only human-judged pairs of train queries (~20 per query).
* ``union``: judged pairs plus every unjudged top-100 candidate as label 0. Closer to what the
  ranker sees in the funnel, but some unjudged candidates are relevant (false negatives).

Early stopping uses a fixed 10% slice of *train* queries; val is only used to compare models.
"""

from __future__ import annotations

import argparse
import json
import sys

import lightgbm as lgb
import numpy as np
import polars as pl

from shopsearch.data import load_split
from shopsearch.ranking.evaluate import compare, per_query, summarise
from shopsearch.ranking.features import FEATURES, features_path
from shopsearch.retrieval.common import models_dir

LABEL_INT = {"E": 3, "S": 2, "C": 1, "I": 0}
LABEL_GAIN = [0.0, 0.01, 0.1, 1.0]  # gain of label 0..3 = I, C, S, E
ES_FRAC = 0.10

PARAMS = dict(
    objective="lambdarank",
    n_estimators=3000,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    lambdarank_truncation_level=20,
    label_gain=LABEL_GAIN,
    verbose=-1,
    n_jobs=16,
)


def training_rows(df: pl.DataFrame, rows: str) -> pl.DataFrame:
    if rows == "judged":
        d = df.filter(pl.col("esci_label").is_not_null())
    elif rows == "union":
        d = df.filter(pl.col("esci_label").is_not_null() | pl.col("is_candidate"))
    else:
        raise ValueError(rows)
    return d.with_columns(
        pl.col("esci_label")
        .fill_null("I")
        .replace_strict(LABEL_INT, return_dtype=pl.Int32)
        .alias("y")
    ).sort("query_id", "product_id")


def groups(d: pl.DataFrame) -> np.ndarray:
    return d.group_by("query_id", maintain_order=True).len()["len"].to_numpy()


def fit(
    train: pl.DataFrame, rows: str, seed: int, extra: list[str] | None = None
) -> lgb.LGBMRanker:
    feats = FEATURES + (extra or [])
    d = training_rows(train, rows)
    qids = np.sort(d["query_id"].unique().to_numpy())
    es_ids = np.random.default_rng(0).choice(qids, size=round(ES_FRAC * qids.size), replace=False)
    is_es = d["query_id"].is_in(es_ids.tolist())
    tr, es = d.filter(~is_es), d.filter(is_es)
    model = lgb.LGBMRanker(**PARAMS, random_state=seed)
    model.fit(
        tr.select(feats).to_numpy(),
        tr["y"].to_numpy(),
        group=groups(tr),
        eval_set=[(es.select(feats).to_numpy(), es["y"].to_numpy())],
        eval_group=[groups(es)],
        eval_at=[10],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    return model


def predict(
    model: lgb.LGBMRanker, df: pl.DataFrame, extra: list[str] | None = None
) -> pl.DataFrame:
    x = df.select(FEATURES + (extra or [])).to_numpy()
    return df.select("query_id", "product_id", "is_candidate", "esci_label").with_columns(
        pl.Series("score", model.predict(x, num_iteration=model.best_iteration_))
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="LambdaMART ranker (Step 3a)")
    p.add_argument("--rows", choices=["judged", "union"], default="judged")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--locale", default="us")
    p.add_argument("--extra", nargs="*", default=[], help="extra feature columns (e.g. student)")
    p.add_argument("--name", default=None)
    p.add_argument("--context", action="store_true", help="v2 item 6: add context features")
    p.add_argument(
        "--train-features",
        default="train",
        help="train (in-sample dense) or train_cf (cross-fitted)",
    )
    args = p.parse_args(argv)
    name = args.name or f"lgbm_{args.rows}"

    train = pl.read_parquet(features_path(args.train_features, args.locale))
    val = pl.read_parquet(features_path("val", args.locale))
    if args.extra:
        # Stack: student scores as extra features; train only on the stack slice of train
        # queries, which the student never saw (scores are out-of-sample, as on val/test).
        from shopsearch.retrieval.common import runs_dir

        seed0 = args.seeds[0]
        ext = {
            sp: pl.read_parquet(runs_dir(args.locale) / f"student_s{seed0}_{sp}.parquet").select(
                "query_id", "product_id", *args.extra
            )
            for sp in ("train", "val")
        }
        train = train.join(ext["train"], on=["query_id", "product_id"], how="inner")
        val = val.join(ext["val"], on=["query_id", "product_id"], how="left")
        print(
            f"stack: {train['query_id'].n_unique():,} train queries (stack slice), student seed {seed0}"
        )
    if args.context:
        from shopsearch.ranking.context import CONTEXT_FEATURES, add_context

        train = add_context(train, "train", args.locale)
        val = add_context(val, "val", args.locale)
        args.extra = args.extra + CONTEXT_FEATURES
    _, qrels = load_split("val", args.locale)

    base = per_query(val.with_columns((-pl.col("rank_rrf")).cast(pl.Float64).alias("score")), qrels)
    print("retrieval order:", summarise(base))
    per_seed = []
    out_dir = models_dir() / name
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        model = fit(train, args.rows, seed, args.extra)
        model.booster_.save_model(
            str(out_dir / f"seed{seed}.txt"), num_iteration=model.best_iteration_
        )
        scored = predict(model, val, args.extra)
        scored.write_parquet(out_dir / f"val_scores_seed{seed}.parquet")
        s = per_query(scored, qrels)
        per_seed.append(s)
        print(f"seed {seed} (best iter {model.best_iteration_}):", summarise(s))
        print("   vs retrieval order:", compare(base, s))
        imp = sorted(
            zip(FEATURES + args.extra, model.booster_.feature_importance("gain"), strict=True),
            key=lambda t: -t[1],
        )
        (out_dir / f"importance_seed{seed}.json").write_text(
            json.dumps([(f, float(g)) for f, g in imp], indent=1)
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
