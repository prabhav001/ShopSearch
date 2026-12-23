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


def student_dir(seed: int):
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


def training_rows(locale: str) -> pl.DataFrame:
    teacher = pl.read_parquet(runs_dir(locale) / "teacher_train.parquet")
    _, qrels = load_split("train", locale)
    held = stack_slice_ids(locale)
    teacher = teacher.filter(~pl.col("query_id").is_in(list(held)))
    return teacher.join(
        qrels.select("query_id", "product_id", "esci_label"),
        on=["query_id", "product_id"],
        how="left",
    )


def cmd_train(seeds: list[int], locale: str) -> None:
    queries, _ = load_split("train", locale)
    data = PairData(queries, load_corpus(locale))
    rows = training_rows(locale)
    print(f"{rows.height:,} rows, {rows['esci_label'].is_not_null().sum():,} judged")
    tok = load_tokenizer(BASE)
    for seed in seeds:
        torch.manual_seed(seed)
        model = PairModel(BASE, ("cls", "kd"))
        info = train_model(
            model, tok, data, rows, max_len=MAX_LEN, batch_size=BATCH, lr=LR, epochs=EPOCHS,
            seed=seed, loss_fn=make_loss(),
        )  # fmt: skip
        model.save(
            student_dir(seed),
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
        print("saved student", seed, info)


def cmd_score(seeds: list[int], split: str, locale: str, allow_test: bool = False) -> None:
    queries, _ = load_split(split, locale, allow_test=allow_test)
    data = PairData(queries, load_corpus(locale))
    pairs = pl.read_parquet(features_path(split, locale), columns=["query_id", "product_id"])
    if split == "train":  # only the held-out stack slice is needed (and is out-of-sample)
        pairs = pairs.filter(pl.col("query_id").is_in(list(stack_slice_ids(locale))))
    for seed in seeds:
        model, meta = PairModel.load(student_dir(seed))
        tok = load_tokenizer(meta["base"])
        logits = score_pairs(model, tok, data, pairs, max_len=meta["max_len"], batch_size=512)
        out = pairs.with_columns(
            pl.Series("student_cls", logits_to_scores(logits["cls"])),
            pl.Series("student_kd", logits_to_scores(logits["kd"])),
        )
        out.write_parquet(runs_dir(locale) / f"student_s{seed}_{split}.parquet")
        print(split, seed, out.shape)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Distilled student (Step 3c)")
    p.add_argument("cmd", choices=["train", "score"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--splits", nargs="+", default=["val"])
    p.add_argument("--locale", default="us")
    args = p.parse_args(argv)
    if args.cmd == "train":
        cmd_train(args.seeds, args.locale)
    else:
        for s in args.splits:
            cmd_score(args.seeds, s, args.locale, allow_test=s == "test")
    return 0


if __name__ == "__main__":
    sys.exit(main())
