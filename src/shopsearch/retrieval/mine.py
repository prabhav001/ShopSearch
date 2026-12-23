"""Version 2, item 7: hard negatives mined from the retriever, false negatives removed by the teacher.

    SHOPSEARCH_STAGE=v2 python -m shopsearch.retrieval.mine candidates      # CPU: pairs to score
    SHOPSEARCH_STAGE=v2 python -m shopsearch.ranking.teacher score --name teacher_x --splits mine   # GPU
    SHOPSEARCH_STAGE=v2 python -m shopsearch.retrieval.finetune --variant teacher_mined --extra    # GPU

Mining the retriever's own top results as negatives is the classic way to get hard negatives,
but in ESCI many top results are relevant products nobody judged (false negatives), which teach
the model to push good products down. Following the "denoise with a cross-encoder" approach
(see docs/REVIEW.md item 7, NV-Retriever), each query's top TOP_K candidates (fine-tuned
retriever for reduced train queries, BM25 for the extra queries) minus its judged E/S/C
products are scored by the teacher; only those with P(I) > MIN_P_IRRELEVANT may be used as negatives. Judged I products stay eligible as before.
"""

from __future__ import annotations

import argparse
import sys

import polars as pl

from shopsearch.data import load_split
from shopsearch.retrieval.common import load_run, runs_dir

TOP_K = 30
MIN_P_IRRELEVANT = 0.7  # teacher P(I) above this = confidently irrelevant (D48)
# (A first cut "expected gain < 0.02" kept 192 of 1.93M candidates: nearly every candidate has
# some Substitute probability, so the gain is rarely that low.)
DENSE_RUN = "dense_ft_x_s0"


def candidates(locale: str = "us") -> pl.DataFrame:
    from shopsearch.data_large import load_extra

    _, qrels = load_split("train", locale)
    _, xr = load_extra(locale)
    judged_pos = pl.concat(
        [
            qrels.select("query_id", "product_id", "esci_label"),
            xr.select("query_id", "product_id", "esci_label"),
        ]
    ).filter(pl.col("esci_label") != "I")
    reduced = load_run(DENSE_RUN, "train", locale, k=TOP_K).select("query_id", "product_id", "rank")
    extra = load_run("bm25", "extra", locale, k=TOP_K).select("query_id", "product_id", "rank")
    cands = pl.concat([reduced, extra]).join(
        judged_pos.select("query_id", "product_id"), on=["query_id", "product_id"], how="anti"
    )
    cands = cands.sort("query_id", "rank")
    cands.write_parquet(runs_dir(locale) / "mine_candidates.parquet")
    print("mining candidates", cands.shape, "queries", cands["query_id"].n_unique())
    return cands


def negatives(teacher: str = "teacher_x", locale: str = "us") -> pl.DataFrame:
    """query_id, neg_id: mined candidates the teacher finds irrelevant (P(I) > MIN_P_IRRELEVANT)."""
    from shopsearch.ranking.crossenc import CLASSES, logits_to_scores

    t = pl.read_parquet(runs_dir(locale) / f"{teacher}_mine.parquet")
    g = logits_to_scores(t.select([f"logit_{c}" for c in CLASSES]).to_numpy())
    import torch

    p_i = (
        torch.from_numpy(t.select([f"logit_{c}" for c in CLASSES]).to_numpy())
        .softmax(-1)
        .numpy()[:, CLASSES.index("I")]
    )
    t = t.with_columns(pl.Series("gain", g), pl.Series("p_i", p_i))
    kept = t.filter(pl.col("p_i") > MIN_P_IRRELEVANT)
    print(
        f"mined negatives: kept {kept.height:,} of {t.height:,} ({kept.height / t.height:.0%}); removed as likely relevant: {(t['gain'] >= 0.1).sum():,}"
    )
    return kept.select("query_id", pl.col("product_id").alias("neg_id"))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Teacher-filtered hard-negative mining (v2 item 7)")
    p.add_argument("cmd", choices=["candidates", "stats"])
    args = p.parse_args(argv)
    if args.cmd == "candidates":
        candidates()
    else:
        negatives()
    return 0


if __name__ == "__main__":
    sys.exit(main())
