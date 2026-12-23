"""Step 3c: distilled multi-task student.

    python -m shopsearch.ranking.student train --seeds 0 1 2
    python -m shopsearch.ranking.student score --seeds 0 1 2

A 6-layer MiniLM (initialised from a cross-encoder already trained for passage relevance on
MS MARCO) with two heads on the shared [CLS] vector:

* ``cls``: cross-entropy on the human ESCI label (judged pairs only, masked elsewhere);
* ``kd``: KL(teacher || student) on the teacher's class distribution, for judged pairs and for
  the unjudged candidates the teacher scored.

loss = CE + KD_WEIGHT * KL. Scores = expected gain from the chosen head (both are reported).

Stack slice: a fixed STACK_FRAC of train queries is held out of student training. The stacked
LambdaMART (student score as a feature) trains only on those queries, so the student scores it
learns from are out-of-sample, as they will be on val, test and in the service.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

from shopsearch.data import load_split
from shopsearch.ranking.crossenc import (
    CLASS_ID,
    CLASSES,
    DEFAULT_DEVICE,
    PairData,
    PairModel,
    load_tokenizer,
    logits_to_scores,
    score_pairs,
    train_model,
)
from shopsearch.ranking.features import features_path
from shopsearch.retrieval.common import load_corpus, models_dir, runs_dir

BASE = "cross-encoder/ms-marco-MiniLM-L6-v2"
MAX_LEN = 128
BATCH = 64
LR = 5e-5
EPOCHS = 1.0
KD_WEIGHT = 1.0
STACK_FRAC = 0.15
STACK_SEED = 123
TEMPERATURE = 1.0
LOGIT_COLS = [f"logit_{c}" for c in CLASSES]


def stack_slice_ids(locale: str = "us") -> set[int]:
    queries, _ = load_split("train", locale)
    ids = np.sort(queries["query_id"].to_numpy())
    pick = np.random.default_rng(STACK_SEED).choice(
        ids, size=round(STACK_FRAC * ids.size), replace=False
    )
    return set(pick.tolist())


N_FOLDS = 5
FOLD_SEED = 11  # v2 item 5: out-of-fold students over all train queries


def fold_of_train(locale: str = "us") -> dict[int, int]:
    queries, _ = load_split("train", locale)
    ids = np.sort(queries["query_id"].to_numpy())
    folds = np.random.default_rng(FOLD_SEED).permutation(ids.size) % N_FOLDS
    return dict(zip(ids.tolist(), folds.tolist(), strict=True))


def fold_ids(fold: int, locale: str = "us") -> set[int]:
    return {q for q, f in fold_of_train(locale).items() if f == fold}


def student_dir(seed: int, fold: int | None = None):
    if fold is not None:
        return models_dir() / f"student_f{fold}_s{seed}"
    return models_dir() / f"student_s{seed}"


def make_loss(device: str = DEFAULT_DEVICE):
    def loss_fn(out: dict[str, torch.Tensor], b: pl.DataFrame) -> torch.Tensor:
        labels = b["esci_label"].to_list()
        mask = torch.tensor([lab is not None for lab in labels], device=device)
        y = torch.tensor(
            [CLASS_ID.get(lab, 0) if lab is not None else 0 for lab in labels], device=device
        )
        ce = F.cross_entropy(out["cls"].float(), y, reduction="none")
        ce = (ce * mask).sum() / mask.sum().clamp(min=1)
        t = torch.tensor(b.select(LOGIT_COLS).to_numpy(), device=device, dtype=torch.float32)
        kd = (
            F.kl_div(
                F.log_softmax(out["kd"].float() / TEMPERATURE, -1),
                F.log_softmax(t / TEMPERATURE, -1),
                log_target=True,
                reduction="batchmean",
            )
            * TEMPERATURE**2
        )
        return ce + KD_WEIGHT * kd

    return loss_fn


EXTRA_UNJUDGED_PER_QUERY = 8  # v2: unjudged teacher-scored candidates kept per extra query


def extra_rows(locale: str, teacher_name: str, seed: int = 0) -> pl.DataFrame:
    """v2 item 1: teacher-scored rows of the extra train queries: every judged pair plus up to
    EXTRA_UNJUDGED_PER_QUERY random unjudged BM25 candidates per query."""
    from shopsearch.data_large import load_extra

    _, xr = load_extra(locale)
    t = pl.read_parquet(runs_dir(locale) / f"{teacher_name}_extra.parquet")
    t = t.join(
        xr.select("query_id", "product_id", "esci_label"), on=["query_id", "product_id"], how="left"
    )
    judged = t.filter(pl.col("esci_label").is_not_null())
    unj = t.filter(pl.col("esci_label").is_null())
    rng = np.random.default_rng(seed)
    unj = (
        unj.with_columns(pl.Series("r", rng.random(unj.height)))
        .sort("query_id", "r")
        .with_columns(pl.int_range(pl.len()).over("query_id").alias("i"))
        .filter(pl.col("i") < EXTRA_UNJUDGED_PER_QUERY)
        .drop("r", "i")
    )
    return pl.concat([judged, unj])


def training_rows(
    locale: str, teacher_name: str = "teacher", fold: int | None = None
) -> pl.DataFrame:
    """Teacher-scored train rows. fold=None: all train queries except the v1 stack slice;
    fold=k: all train queries except fold k (v2 item 5, out-of-fold students)."""
    teacher = pl.read_parquet(runs_dir(locale) / f"{teacher_name}_train.parquet")
    _, qrels = load_split("train", locale)
    held = stack_slice_ids(locale) if fold is None else fold_ids(fold, locale)
    teacher = teacher.filter(~pl.col("query_id").is_in(list(held)))
    return teacher.join(
        qrels.select("query_id", "product_id", "esci_label"),
        on=["query_id", "product_id"],
        how="left",
    )


def cmd_train(
    seeds: list[int],
    locale: str,
    teacher_name: str = "teacher",
    extra: bool = False,
    fold: int | None = None,
    extra_only: bool = False,
    init: str | None = None,
) -> None:
    """extra (v2 item 1, D30): stage 1 = reduced + extra rows, stage 2 = reduced rows only.
    extra_only (needs extra): train only a stage 1 on the extra queries' rows, saved as
    student_xpre_s<seed>; it has seen no reduced train query, so it can start every
    out-of-fold student. init: start from that saved student (stage 2 only)."""
    queries, _ = load_split("train", locale)
    rows = training_rows(locale, teacher_name, fold)
    if extra:
        from shopsearch.data_large import load_extra, training_products

        xq, _ = load_extra(locale)
        queries = pl.concat([queries.select("query_id", "query"), xq.select("query_id", "query")])
        products = training_products(locale)
    else:
        products = load_corpus(locale)
    data = PairData(queries, products)
    print(f"{rows.height:,} rows, {rows['esci_label'].is_not_null().sum():,} judged")
    tok = load_tokenizer(BASE)
    for seed in seeds:
        torch.manual_seed(seed)
        if init:
            model, _ = PairModel.load(models_dir() / init, device="cpu")
            model.train()
        else:
            model = PairModel(BASE, ("cls", "kd"))
        stages = {}
        if extra_only:
            xrows = extra_rows(locale, teacher_name, seed)
            info = train_model(
                model, tok, data, xrows, max_len=MAX_LEN, batch_size=BATCH, lr=LR, epochs=1.0,
                seed=seed, loss_fn=make_loss(),
            )  # fmt: skip
            model.save(
                models_dir() / f"student_xpre_s{seed}",
                {"max_len": MAX_LEN, "seed": seed, "teacher": teacher_name, **info},
            )
            print("saved extra-only stage 1", seed, info, flush=True)
            continue
        if extra and not init:
            xrows = extra_rows(locale, teacher_name, seed)
            rows1 = pl.concat([rows.select(xrows.columns), xrows])
            print(f"stage 1: {rows1.height:,} rows ({xrows.height:,} extra)", flush=True)
            stages["stage1"] = train_model(
                model, tok, data, rows1, max_len=MAX_LEN, batch_size=BATCH, lr=LR, epochs=1.0,
                seed=seed, loss_fn=make_loss(),
            )  # fmt: skip
        info = train_model(
            model, tok, data, rows, max_len=MAX_LEN, batch_size=BATCH, lr=LR, epochs=EPOCHS,
            seed=seed, loss_fn=make_loss(),
        )  # fmt: skip
        info = {
            **info,
            "teacher": teacher_name,
            "extra": extra,
            "stages": stages,
            "fold": fold,
            "init": init,
        }
        model.save(
            student_dir(seed, fold),
            {
                "max_len": MAX_LEN,
                "batch": BATCH,
                "lr": LR,
                "epochs": EPOCHS,
                "seed": seed,
                "kd_weight": KD_WEIGHT,
                **info,
            },
        )
        print("saved student", seed, info, flush=True)


def cmd_score(
    seeds: list[int], split: str, locale: str, allow_test: bool = False, fold: int | None = None
) -> None:
    queries, _ = load_split(split, locale, allow_test=allow_test)
    data = PairData(queries, load_corpus(locale))
    pairs = pl.read_parquet(features_path(split, locale), columns=["query_id", "product_id"])
    if split == "train":  # only queries this student never saw (out-of-sample)
        held = stack_slice_ids(locale) if fold is None else fold_ids(fold, locale)
        pairs = pairs.filter(pl.col("query_id").is_in(list(held)))
    for seed in seeds:
        model, meta = PairModel.load(student_dir(seed, fold))
        tok = load_tokenizer(meta["base"])
        logits = score_pairs(model, tok, data, pairs, max_len=meta["max_len"], batch_size=512)
        out = pairs.with_columns(
            pl.Series("student_cls", logits_to_scores(logits["cls"])),
            pl.Series("student_kd", logits_to_scores(logits["kd"])),
        )
        name = f"student_s{seed}" if fold is None else f"student_f{fold}_s{seed}"
        out.write_parquet(runs_dir(locale) / f"{name}_{split}.parquet")
        print(split, seed, fold, out.shape, flush=True)


def cmd_assemble(seed: int, locale: str = "us") -> None:
    """Out-of-fold train scores (each fold scored by the student that did not see it) and the
    5-student average on val -> student_oof_s{seed}_{train,val}.parquet."""
    d = runs_dir(locale)
    train = pl.concat(
        [pl.read_parquet(d / f"student_f{f}_s{seed}_train.parquet") for f in range(N_FOLDS)]
    )
    val = (
        pl.concat(
            [pl.read_parquet(d / f"student_f{f}_s{seed}_val.parquet") for f in range(N_FOLDS)]
        )
        .group_by("query_id", "product_id")
        .agg(pl.col("student_cls").mean(), pl.col("student_kd").mean())
    )
    train.write_parquet(d / f"student_oof_s{seed}_train.parquet")
    val.write_parquet(d / f"student_oof_s{seed}_val.parquet")
    print("assembled", train.shape, val.shape)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Distilled student (Step 3c)")
    p.add_argument("cmd", choices=["train", "score", "assemble"])
    p.add_argument("--fold", type=int, default=None, help="v2 item 5: out-of-fold student k (0-4)")
    p.add_argument(
        "--extra-only", action="store_true", help="stage 1 on the extra queries only (with --extra)"
    )
    p.add_argument("--init", default=None, help="start from this saved student (models/<name>)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--splits", nargs="+", default=["val"])
    p.add_argument("--locale", default="us")
    p.add_argument("--teacher", default="teacher", help="teacher run name (v2: teacher_x)")
    p.add_argument(
        "--extra", action="store_true", help="v2 item 1: stage 1 on reduced + extra rows"
    )
    args = p.parse_args(argv)
    if args.cmd == "train":
        cmd_train(
            args.seeds, args.locale, args.teacher, args.extra, args.fold, args.extra_only, args.init
        )
    elif args.cmd == "assemble":
        for seed in args.seeds:
            cmd_assemble(seed, args.locale)
    else:
        for s in args.splits:
            cmd_score(args.seeds, s, args.locale, allow_test=s == "test", fold=args.fold)
    return 0


if __name__ == "__main__":
    sys.exit(main())
