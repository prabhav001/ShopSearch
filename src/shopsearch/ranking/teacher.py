"""Step 3b: cross-encoder teacher.

    python -m shopsearch.ranking.teacher train
    python -m shopsearch.ranking.teacher score --splits val train

``train``: fine-tune on all judged pairs of train queries (4-way ESCI classification).
``score``: teacher logits for (a) every val pair in the features frame (candidates + judged),
(b) every judged train pair, (c) UNJUDGED_PER_QUERY random unjudged top-100 candidates of each
train query (the extra distillation data for the student). Written to
``runs/<locale>/teacher_<split>.parquet`` with columns query_id, product_id, logit_E..logit_I.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import polars as pl

from shopsearch.data import load_split
from shopsearch.ranking.crossenc import (
    CLASSES,
    PairData,
    PairModel,
    ce_loss,
    load_tokenizer,
    score_pairs,
    train_model,
)
from shopsearch.ranking.features import features_path
from shopsearch.retrieval.common import load_corpus, models_dir, runs_dir

BASE = "cross-encoder/ms-marco-electra-base"  # DeBERTa-v3-base paged on the shared GPU (9 s/step)
MAX_LEN = 128
BATCH = 32
LR = 2e-5
EPOCHS = 1.0
UNJUDGED_PER_QUERY = 32
SEED = 0


def teacher_dir():
    return models_dir() / "teacher"


def cmd_train(locale: str, max_steps_frac: float = 1.0) -> None:
    queries, qrels = load_split("train", locale)
    products = load_corpus(locale)
    data = PairData(queries, products)
    rows = qrels.select("query_id", "product_id", "esci_label")
    tok = load_tokenizer(BASE)
    model = PairModel(BASE, ("cls",))
    info = train_model(
        model, tok, data, rows, max_len=MAX_LEN, batch_size=BATCH, lr=LR,
        epochs=EPOCHS * max_steps_frac, seed=SEED, loss_fn=ce_loss,
    )  # fmt: skip
    model.save(
        teacher_dir(),
        {
            "max_len": MAX_LEN,
            "batch": BATCH,
            "lr": LR,
            "epochs": EPOCHS * max_steps_frac,
            "seed": SEED,
            **info,
        },
    )
    print("saved teacher", info)


def pairs_to_score(split: str, locale: str) -> pl.DataFrame:
    feats = pl.read_parquet(
        features_path(split, locale),
        columns=["query_id", "product_id", "esci_label", "is_candidate"],
    )
    if split != "train":
        return feats.select("query_id", "product_id")
    judged = feats.filter(pl.col("esci_label").is_not_null())
    unj = feats.filter(pl.col("esci_label").is_null() & pl.col("is_candidate"))
    rng = np.random.default_rng(SEED)
    unj = (
        unj.with_columns(pl.Series("r", rng.random(unj.height)))
        .sort("query_id", "r")
        .with_columns(pl.int_range(pl.len()).over("query_id").alias("i"))
        .filter(pl.col("i") < UNJUDGED_PER_QUERY)
    )
    return pl.concat(
        [judged.select("query_id", "product_id"), unj.select("query_id", "product_id")]
    ).sort("query_id", "product_id")


def cmd_score(splits: list[str], locale: str) -> None:
    model, meta = PairModel.load(teacher_dir())
    tok = load_tokenizer(meta["base"])
    products = load_corpus(locale)
    for split in splits:
        queries, _ = load_split(split, locale, allow_test=split == "test")
        pairs = pairs_to_score(split, locale)
        logits = score_pairs(
            model, tok, PairData(queries, products), pairs, max_len=meta["max_len"], batch_size=256
        )["cls"]
        out = pairs.with_columns(
            [pl.Series(f"logit_{c}", logits[:, i]) for i, c in enumerate(CLASSES)]
        )
        out.write_parquet(runs_dir(locale) / f"teacher_{split}.parquet")
        print(split, out.shape)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Cross-encoder teacher (Step 3b)")
    p.add_argument("cmd", choices=["train", "score"])
    p.add_argument("--splits", nargs="+", default=["val", "train"])
    p.add_argument("--locale", default="us")
    p.add_argument("--frac", type=float, default=1.0, help="fraction of an epoch (smoke tests)")
    args = p.parse_args(argv)
    if args.cmd == "train":
        cmd_train(args.locale, args.frac)
    else:
        cmd_score(args.splits, args.locale)
    return 0


if __name__ == "__main__":
    sys.exit(main())
