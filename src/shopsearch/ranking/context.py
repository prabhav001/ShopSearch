"""Version 2, item 6: context features for LambdaMART.

Added on top of the 32 base features (``ranking.features``):

* Candidate-list statistics: for a few strong signals, the gap to the best candidate of the
  same query and a z-score within the query's candidates. Computed over the *candidate list*
  only (what the service sees), never over the judged set, so no label information leaks;
  judged products outside the candidates are compared with the same candidate statistics.
  (JD's KDD Cup 2022 solution gained +0.008 from per-query model statistics.)
* Negation: for queries with "without X", "not X", "no X", "non X", "X-free", whether the
  product's title / text contains the negated term X (stemmed), and title coverage of the
  query's other terms. LambdaMART was below retrieval order on negation queries (0.301 vs 0.313
  test) because overlap features reward the negated word.
* Rivals: share of the query's top-10 retrieval candidates that share this product's brand, and
  whether the brand is the most common one there (the AMLC 2026 winners' rival features).
"""

from __future__ import annotations

import re

import polars as pl

from shopsearch.data import load_split
from shopsearch.ranking.lexical import tokenize
from shopsearch.retrieval.common import load_corpus

STAT_COLS = ["dense_cos", "bm25_text", "bm25_title", "qcov_title", "qcov_text"]
NEG_RE = re.compile(
    r"\b(?:without|not|no|non|except|excluding)\s+(?:a\s+|an\s+|the\s+|any\s+)?([a-z0-9]+)"
)
FREE_RE = re.compile(r"\b([a-z0-9]+)[- ]free\b")
CONTEXT_FEATURES = (
    [f"{c}_gap_max" for c in STAT_COLS]
    + [f"{c}_z" for c in STAT_COLS]
    + [
        "neg_in_title",
        "neg_in_text",
        "qcov_title_nonneg",
        "brand_share_top10",
        "brand_is_top10_mode",
    ]
)


def negated_terms(query: str) -> set[str]:
    q = query.lower()
    words = NEG_RE.findall(q) + FREE_RE.findall(q)
    return set(tokenize([" ".join(words)])[0]) if words else set()


def add_context(
    df: pl.DataFrame, split: str, locale: str = "us", allow_test: bool = False
) -> pl.DataFrame:
    """df: a features frame (query_id, product_id, is_candidate, rank_rrf, base features)."""
    # 1. candidate-list statistics
    cand = df.filter(pl.col("is_candidate"))
    stats = cand.group_by("query_id").agg(
        *[pl.col(c).max().alias(f"{c}__max") for c in STAT_COLS],
        *[pl.col(c).mean().alias(f"{c}__mean") for c in STAT_COLS],
        *[pl.col(c).std().alias(f"{c}__std") for c in STAT_COLS],
    )
    out = (
        df.join(stats, on="query_id", how="left")
        .with_columns(
            *[(pl.col(c) - pl.col(f"{c}__max")).alias(f"{c}_gap_max") for c in STAT_COLS],
            *[
                (
                    (pl.col(c) - pl.col(f"{c}__mean")) / (pl.col(f"{c}__std").fill_null(0) + 1e-6)
                ).alias(f"{c}_z")
                for c in STAT_COLS
            ],
        )
        .drop([f"{c}__{s}" for c in STAT_COLS for s in ("max", "mean", "std")])
    )

    # 2. negation (only the ~10% of queries with a negation are tokenised)
    queries, _ = load_split(split, locale, allow_test=allow_test)
    negs = {
        q: negated_terms(t)
        for q, t in zip(queries["query_id"].to_list(), queries["query"].to_list(), strict=True)
    }
    negs = {q: t for q, t in negs.items() if t}
    products = load_corpus(locale, ["product_id", "title", "brand", "text"])
    neg_rows = (
        out.filter(pl.col("query_id").is_in(list(negs)))
        .select("query_id", "product_id")
        .join(products, on="product_id", how="left")
    )
    qterms = {
        q: set(tokenize([t])[0])
        for q, t in zip(queries["query_id"].to_list(), queries["query"].to_list(), strict=True)
        if q in negs
    }
    vals = []
    for qid, pid, title, text in neg_rows.select(
        "query_id", "product_id", "title", "text"
    ).iter_rows():
        nt = negs[qid]
        tt = set(tokenize([title or ""])[0])
        xt = set(tokenize([text or ""])[0])
        pos = qterms[qid] - nt
        vals.append(
            (qid, pid, float(bool(nt & tt)), float(bool(nt & xt)), len(pos & tt) / max(len(pos), 1))
        )
    neg = pl.DataFrame(
        vals,
        schema=["query_id", "product_id", "neg_in_title", "neg_in_text", "qcov_title_nonneg"],
        orient="row",
    )
    out = out.join(neg, on=["query_id", "product_id"], how="left").with_columns(
        pl.col("neg_in_title").fill_null(-1.0), pl.col("neg_in_text").fill_null(-1.0),
        pl.col("qcov_title_nonneg").fill_null(pl.col("qcov_title")),
    )  # fmt: skip

    # 3. rivals: brand distribution of the top-10 retrieval candidates
    brand = products.select(
        "product_id", pl.col("brand").str.to_lowercase().str.strip_chars().alias("b")
    )
    top10 = (
        cand.filter(pl.col("rank_rrf") <= 10)
        .select("query_id", "product_id")
        .join(brand, on="product_id", how="left")
    )
    share = (
        top10.group_by("query_id", "b")
        .len()
        .with_columns(
            (pl.col("len") / pl.col("len").sum().over("query_id")).alias("brand_share_top10")
        )
    )
    mode = (
        share.sort(["query_id", "len"], descending=[False, True])
        .group_by("query_id", maintain_order=True)
        .first()
        .select("query_id", pl.col("b").alias("mode_b"))
    )
    out = (
        out.join(brand, on="product_id", how="left")
        .join(share.select("query_id", "b", "brand_share_top10"), on=["query_id", "b"], how="left")
        .join(mode, on="query_id", how="left")
        .with_columns(
            pl.col("brand_share_top10").fill_null(0.0),
            (pl.col("b").is_not_null() & (pl.col("b") == pl.col("mode_b")))
            .cast(pl.Float32)
            .alias("brand_is_top10_mode"),
        )
        .drop("b", "mode_b")
    )
    return out.with_columns([pl.col(c).cast(pl.Float32) for c in CONTEXT_FEATURES])
