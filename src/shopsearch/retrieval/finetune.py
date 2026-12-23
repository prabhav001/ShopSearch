"""Step 2b: fine-tune the bi-encoder with in-batch and hard negatives.

    python -m shopsearch.retrieval.finetune --variant judged_i --seed 0

Positives: (query, product) pairs labelled E on *train* queries (val and test never seen).
Loss: CachedMultipleNegativesRankingLoss (MNRL computed with GradCache): every other product in
the batch is a negative for free, and the batch of 256 is processed in mini-batches of 32, so
peak GPU memory stays near 3 GB on a GPU shared with another workload. Same loss and gradients
as plain MNRL. Products are cut to 128 tokens for training (256 at encoding time).
The NO_DUPLICATES batch sampler keeps a query's other exact products out of its batch, where
they would be counted as negatives.

Hard-negative variants (one negative per pair):

* ``none``        in-batch negatives only.
* ``judged_i``    a random product labelled I for the same query (human-judged irrelevant).
* ``bm25_i``      the I-labelled product BM25 ranks highest for the query (judged and hard).
* ``bm25_unjudged`` the top BM25 result that nobody judged for the query. This is what "mine
  the retriever's top results" does without checking; many are relevant, so it is a test of the
  false-negative problem, not a recommended recipe.

Only 10,657 of 18,799 train queries have an I label. Pairs of queries without a negative are
kept as (anchor, positive) pairs in a second dataset trained alongside the triples, instead of
being dropped (that would lose 42% of positives).
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import polars as pl
from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.sentence_transformer import losses
from sentence_transformers.training_args import BatchSamplers

from shopsearch.data import load_split
from shopsearch.retrieval.common import load_corpus, load_run, models_dir
from shopsearch.retrieval.dense import DEFAULT_PROMPT, DOC_MAX_TOKENS

VARIANTS = ("none", "judged_i", "bm25_i", "bm25_unjudged", "teacher_mined")
FOLD_SEED = 7  # 2-fold split of train queries for cross-fitted ranking features (Step 3a)


def fold_ids(fold: str, locale: str = "us") -> set[int]:
    """Train query ids of fold "A" or "B" (a fixed random half each)."""
    queries, _ = load_split("train", locale)
    ids = np.sort(queries["query_id"].to_numpy())
    a = set(
        np.random.default_rng(FOLD_SEED).choice(ids, size=ids.size // 2, replace=False).tolist()
    )
    return a if fold == "A" else set(ids.tolist()) - a


UNJUDGED_MAX_RANK = 10  # bm25_unjudged: pick from the top 10 unjudged BM25 results
TRAIN_MAX_TOKENS = 128
MINI_BATCH = 32  # 3.2 GB peak; 64 needed 5.8 GB, too close to what the shared GPU leaves


def build_pairs(
    variant: str, seed: int, locale: str = "us", fold: str | None = None, extra: bool = False
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Returns (triples, pairs) with query text and product text columns.

    extra=True (v2 item 1): add the full ESCI version's extra train queries (data_large). Their
    E pairs are extra positives; their few I labels are judged negatives like the reduced
    version's. Only for the variants that need no retrieval run (none, judged_i)."""
    queries, qrels = load_split("train", locale)
    if fold:
        keep = list(fold_ids(fold, locale))
        queries = queries.filter(pl.col("query_id").is_in(keep))
        qrels = qrels.filter(pl.col("query_id").is_in(keep))
    if extra:
        if variant not in ("none", "judged_i", "teacher_mined"):
            raise ValueError(
                "extra data is supported for the none, judged_i and teacher_mined variants"
            )
        from shopsearch.data_large import load_extra, training_products

        xq, xr = load_extra(locale)
        queries = pl.concat([queries.select("query_id", "query"), xq.select("query_id", "query")])
        qrels = pl.concat(
            [
                qrels.select("query_id", "product_id", "esci_label"),
                xr.select("query_id", "product_id", "esci_label"),
            ]
        )
        corpus = training_products(locale)
    else:
        corpus = load_corpus(locale)
    rng = np.random.default_rng(seed)
    pos = qrels.filter(pl.col("esci_label") == "E").select("query_id", "product_id")

    if variant == "none":
        neg = pl.DataFrame(schema={"query_id": pl.Int64, "neg_id": pl.String})
    elif variant == "judged_i":
        neg = (
            qrels.filter(pl.col("esci_label") == "I")
            .with_columns(
                pl.Series("r", rng.random(qrels.filter(pl.col("esci_label") == "I").height))
            )
            .sort("query_id", "r")
            .select("query_id", pl.col("product_id").alias("neg_id"))
        )
    elif variant == "bm25_i":
        bm25 = load_run("bm25", "train", locale)
        i_lab = qrels.filter(pl.col("esci_label") == "I").select("query_id", "product_id")
        ranked = i_lab.join(
            bm25.select("query_id", "product_id", "rank"), on=["query_id", "product_id"], how="left"
        )
        neg = (
            ranked.with_columns(pl.col("rank").fill_null(10_000))
            .sort("query_id", "rank", "product_id")
            .group_by("query_id", maintain_order=True)
            .first()
            .select("query_id", pl.col("product_id").alias("neg_id"))
        )
    elif variant == "bm25_unjudged":
        bm25 = load_run("bm25", "train", locale, k=200)
        unj = bm25.join(
            qrels.select("query_id", "product_id"), on=["query_id", "product_id"], how="anti"
        )
        top = (
            unj.sort("query_id", "rank")
            .with_columns(pl.int_range(pl.len()).over("query_id").alias("i"))
            .filter(pl.col("i") < UNJUDGED_MAX_RANK)
        )
        neg = (
            top.with_columns(pl.Series("r", rng.random(top.height)))
            .sort("query_id", "r")
            .select("query_id", pl.col("product_id").alias("neg_id"))
        )
    elif variant == "teacher_mined":
        # v2 item 7: judged I products plus retriever-mined candidates the teacher finds irrelevant
        from shopsearch.retrieval.mine import negatives

        judged_i = qrels.filter(pl.col("esci_label") == "I").select(
            "query_id", pl.col("product_id").alias("neg_id")
        )
        neg = pl.concat([judged_i, negatives()]).unique()
    else:
        raise ValueError(f"unknown variant {variant!r}")

    # One negative per pair, drawn independently per pair from the query's candidate negatives.
    neg_lists = neg.group_by("query_id").agg(pl.col("neg_id"))
    joined = pos.join(neg_lists, on="query_id", how="left")
    picks = [
        None if lst is None or len(lst) == 0 else lst[int(rng.integers(len(lst)))]
        for lst in joined["neg_id"].to_list()
    ]
    joined = joined.with_columns(pl.Series("neg_id", picks, dtype=pl.String))

    text = corpus.select("product_id", "text")
    qtext = queries.select("query_id", pl.col("query").alias("anchor"))
    full = (
        joined.join(qtext, on="query_id")
        .join(text.rename({"product_id": "product_id", "text": "positive"}), on="product_id")
        .join(text.rename({"product_id": "neg_id", "text": "negative"}), on="neg_id", how="left")
    )
    triples = full.filter(pl.col("negative").is_not_null()).select("anchor", "positive", "negative")
    pairs = full.filter(pl.col("negative").is_null()).select("anchor", "positive")
    return triples, pairs


def train(
    variant: str,
    seed: int,
    base: str = "BAAI/bge-small-en-v1.5",
    batch_size: int = 256,
    lr: float = 3e-5,
    epochs: float = 1.0,
    locale: str = "us",
    fold: str | None = None,
    extra: bool = False,
) -> str:
    triples, pairs = build_pairs(variant, seed, locale, fold, extra)
    datasets = {}
    if triples.height:
        datasets["triples"] = Dataset.from_polars(
            triples.sample(fraction=1.0, shuffle=True, seed=seed)
        )
    if pairs.height:
        datasets["pairs"] = Dataset.from_polars(pairs.sample(fraction=1.0, shuffle=True, seed=seed))
    print({k: len(v) for k, v in datasets.items()})

    from shopsearch.gpu import limit_gpu_memory

    limit_gpu_memory()
    model = SentenceTransformer(base, device="cuda")
    model.max_seq_length = TRAIN_MAX_TOKENS
    out = (
        models_dir()
        / f"biencoder_{variant}_s{seed}{'_fold' + fold if fold else ''}{'_x' if extra else ''}"
    )
    args = SentenceTransformerTrainingArguments(
        output_dir=str(out / "trainer"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=lr,
        warmup_ratio=0.1,
        lr_scheduler_type="linear",
        bf16=True,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        prompts={"anchor": DEFAULT_PROMPT},
        seed=seed,
        data_seed=seed,
        save_strategy="no",
        logging_steps=50,
        report_to="none",
    )
    loss = losses.CachedMultipleNegativesRankingLoss(model, mini_batch_size=MINI_BATCH)
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=datasets, loss=loss)
    t0 = time.perf_counter()
    trainer.train()
    secs = time.perf_counter() - t0
    model.max_seq_length = DOC_MAX_TOKENS
    model.save(str(out))
    (out / "train_meta.json").write_text(
        json.dumps(
            {
                "variant": variant,
                "seed": seed,
                "base": base,
                "batch_size": batch_size,
                "lr": lr,
                "epochs": epochs,
                "train_max_tokens": TRAIN_MAX_TOKENS,
                "loss": f"CachedMNRL(mini_batch={MINI_BATCH})",
                "n_triples": triples.height,
                "n_pairs": pairs.height,
                "train_seconds": round(secs),
                "fold": fold,
                "extra_data": extra,
            },
            indent=2,
        )
    )
    print(f"trained {variant} seed {seed} in {secs:.0f} s -> {out}")
    return str(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fine-tune the bi-encoder (Step 2b)")
    p.add_argument("--variant", choices=VARIANTS, default="judged_i")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--locale", default="us")
    p.add_argument(
        "--fold", choices=["A", "B"], default=None, help="train on one half of train queries"
    )
    p.add_argument(
        "--extra", action="store_true", help="add the full ESCI version's extra train queries (v2)"
    )
    args = p.parse_args(argv)
    train(
        args.variant,
        args.seed,
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        locale=args.locale,
        fold=args.fold,
        extra=args.extra,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
