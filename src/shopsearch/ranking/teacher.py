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


def teacher_dir(name: str = "teacher"):
    return models_dir() / name


def load_texts(locale: str, extra: bool, fields: bool) -> pl.DataFrame:
    """Product texts for training/scoring: corpus (+ extra products); field-marked if asked."""
    from shopsearch.ranking.crossenc import FIELDS, fielded_text

    cols = ("product_id", *FIELDS) if fields else ("product_id", "text")
    if extra:
        from shopsearch.data_large import training_products

        products = training_products(locale, columns=cols)
    else:
        products = load_corpus(locale, list(cols))
    return fielded_text(products) if fields else products


def cmd_train(
    locale: str,
    max_steps_frac: float = 1.0,
    name: str = "teacher",
    extra_stage1: bool = False,
    base: str = BASE,
    max_len: int = MAX_LEN,
    batch: int = BATCH,
    lr: float = LR,
    fields: bool = False,
    smoothing: float = 0.0,
    fgm_eps: float = 0.0,
) -> None:
    """extra_stage1 (v2 item 1, docs/PROGRESS.md D30): stage 1 = one epoch over the reduced and
    the extra train judgements together; stage 2 = EPOCHS over the reduced train set alone, so the
    class probabilities end calibrated to the harder reduced-version queries.
    v2 item 4 options (KDD Cup 2022 winner's recipe): another base (DeBERTa-v3-large), field
    markers in the product text, label smoothing, FGM adversarial training."""
    from shopsearch.ranking.crossenc import make_ce_loss

    queries, qrels = load_split("train", locale)
    rows = qrels.select("query_id", "product_id", "esci_label")
    if extra_stage1:
        from shopsearch.data_large import load_extra

        xq, xr = load_extra(locale)
        queries = pl.concat([queries.select("query_id", "query"), xq.select("query_id", "query")])
    data = PairData(queries, load_texts(locale, extra_stage1, fields))
    tok = load_tokenizer(base)
    model = PairModel(base, ("cls",))
    loss_fn = make_ce_loss(smoothing)
    stages = {}
    if extra_stage1:
        rows1 = pl.concat([rows, xr.select("query_id", "product_id", "esci_label")])
        stages["stage1"] = train_model(
            model, tok, data, rows1, max_len=max_len, batch_size=batch, lr=lr,
            epochs=1.0 * max_steps_frac, seed=SEED, loss_fn=loss_fn, fgm_eps=fgm_eps,
        )  # fmt: skip
        print("stage 1 done", stages["stage1"], flush=True)
    stages["final"] = train_model(
        model, tok, data, rows, max_len=max_len, batch_size=batch, lr=lr,
        epochs=EPOCHS * max_steps_frac, seed=SEED, loss_fn=loss_fn, fgm_eps=fgm_eps,
    )  # fmt: skip
    model.save(
        teacher_dir(name),
        {
            "max_len": max_len,
            "batch": batch,
            "lr": lr,
            "epochs": EPOCHS * max_steps_frac,
            "seed": SEED,
            "extra_stage1": extra_stage1,
            "fields": fields,
            "label_smoothing": smoothing,
            "fgm_eps": fgm_eps,
            "stages": stages,
        },
    )
    print("saved", name, stages)


def pairs_to_score(split: str, locale: str) -> pl.DataFrame:
    if split == "extra":  # judged extra pairs + unjudged BM25 candidates, for the student
        from shopsearch.data_large import load_extra
        from shopsearch.retrieval.common import load_run

        _, xr = load_extra(locale)
        judged = xr.select("query_id", "product_id")
        unj = load_run("bm25", "extra", locale, k=100).join(
            judged, on=["query_id", "product_id"], how="anti"
        )
        rng = np.random.default_rng(SEED)
        unj = (
            unj.with_columns(pl.Series("r", rng.random(unj.height)))
            .sort("query_id", "r")
            .with_columns(pl.int_range(pl.len()).over("query_id").alias("i"))
            .filter(pl.col("i") < UNJUDGED_PER_QUERY)
        )
        return pl.concat([judged, unj.select("query_id", "product_id")]).sort(
            "query_id", "product_id"
        )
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


def cmd_score(splits: list[str], locale: str, name: str = "teacher") -> None:
    model, meta = PairModel.load(teacher_dir(name))
    tok = load_tokenizer(meta["base"])
    fields = bool(meta.get("fields"))
    products = load_texts(locale, False, fields)
    for split in splits:
        if split == "mine":  # v2 item 7: hard-negative candidates (reduced train + extra queries)
            from shopsearch.data_large import load_extra

            tq, _ = load_split("train", locale)
            xq, _ = load_extra(locale)
            queries = pl.concat([tq.select("query_id", "query"), xq.select("query_id", "query")])
            pairs = pl.read_parquet(runs_dir(locale) / "mine_candidates.parquet").select(
                "query_id", "product_id"
            )
            logits = score_pairs(
                model,
                tok,
                PairData(queries, load_texts(locale, True, fields)),
                pairs,
                max_len=meta["max_len"],
                batch_size=256,
            )["cls"]
            out = pairs.with_columns(
                [pl.Series(f"logit_{c}", logits[:, i]) for i, c in enumerate(CLASSES)]
            )
            out.write_parquet(runs_dir(locale) / f"{name}_{split}.parquet")
            print(split, out.shape)
            continue
        if split == "filter_pool":  # v2 item 2: the learned filter's pool sample (train queries)
            queries, _ = load_split("train", locale)
            pairs = pl.read_parquet(runs_dir(locale) / "filter_pool_train.parquet")
            logits = score_pairs(
                model,
                tok,
                PairData(queries, products),
                pairs,
                max_len=meta["max_len"],
                batch_size=256,
            )["cls"]
            out = pairs.with_columns(
                [pl.Series(f"logit_{c}", logits[:, i]) for i, c in enumerate(CLASSES)]
            )
            out.write_parquet(runs_dir(locale) / f"{name}_{split}.parquet")
            print(split, out.shape)
            continue
        if split == "extra":
            from shopsearch.data_large import load_extra

            queries, _ = load_extra(locale)
            products = load_texts(locale, True, fields)
        else:
            queries, _ = load_split(split, locale, allow_test=split == "test")
        pairs = pairs_to_score(split, locale)
        logits = score_pairs(
            model, tok, PairData(queries, products), pairs, max_len=meta["max_len"], batch_size=256
        )["cls"]
        out = pairs.with_columns(
            [pl.Series(f"logit_{c}", logits[:, i]) for i, c in enumerate(CLASSES)]
        )
        out.write_parquet(runs_dir(locale) / f"{name}_{split}.parquet")
        print(split, out.shape)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Cross-encoder teacher (Step 3b)")
    p.add_argument("cmd", choices=["train", "score"])
    p.add_argument("--splits", nargs="+", default=["val", "train"])
    p.add_argument("--locale", default="us")
    p.add_argument("--frac", type=float, default=1.0, help="fraction of an epoch (smoke tests)")
    p.add_argument(
        "--name", default="teacher", help="model directory under models/ (v2: teacher_x)"
    )
    p.add_argument(
        "--extra-stage1", action="store_true", help="v2 item 1: stage 1 on reduced + extra data"
    )
    p.add_argument("--base", default=BASE, help="v2 item 4: e.g. microsoft/deberta-v3-large")
    p.add_argument("--max-len", type=int, default=MAX_LEN)
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--fields", action="store_true", help="field markers in the product text")
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--fgm", type=float, default=0.0, help="FGM adversarial epsilon (0 = off)")
    args = p.parse_args(argv)
    if args.cmd == "train":
        cmd_train(
            args.locale, args.frac, args.name, args.extra_stage1, args.base, args.max_len,
            args.batch, args.lr, args.fields, args.label_smoothing, args.fgm,
        )  # fmt: skip
    else:
        cmd_score(args.splits, args.locale, args.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
