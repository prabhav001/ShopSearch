"""Version 2, item 2: audit retrieval misses before adding channels ("data first").

    python -m shopsearch.retrieval.miss_audit --run hybrid_ft_judged_i_s0 --k 100

For every val (query, E product) pair whose product is not in the run's top k, records evidence
and assigns ONE cause, checked in this order (first match wins):

* ``typo``: a query token (3+ letters) is unknown to the corpus vocabulary but within edit
  distance 1-2 of a frequent corpus token (likely a misspelling).
* ``number``: the query has a number or model code that the product's text lacks.
* ``brand``: the query names a known brand that is not the product's brand.
* ``no_overlap``: under a third of the query's terms appear anywhere in the product text
  (vocabulary gap: the product never says what the query asks).
* ``thin_text``: the product text is very short (< 15 tokens): little to match on.
* ``ranked_out``: the product matches lexically but other products outrank it (depth, not
  coverage, is the problem: retrieved between rank k and 1000, or just below).

The table of causes decides which channel to build first (one channel per measured miss, as in
the Amazon ML Challenge 2026 winners' design). Val only; test is not touched.
"""

from __future__ import annotations

import argparse
import re
import sys

import polars as pl

from shopsearch.data import load_split, to_markdown
from shopsearch.paths import results_dir
from shopsearch.ranking.lexical import LexicalIndex, tokenize
from shopsearch.retrieval.common import load_corpus, load_run

NUM_RE = re.compile(r"\b(?=\w*\d)\w+\b")  # tokens containing a digit: sizes, model codes
WORD_RE = re.compile(r"[a-z]{3,}")


def edit1(word: str) -> set[str]:
    letters = "abcdefghijklmnopqrstuvwxyz"
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = [a + b[1:] for a, b in splits if b]
    swaps = [a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1]
    replaces = [a + c + b[1:] for a, b in splits if b for c in letters]
    inserts = [a + c + b for a, b in splits for c in letters]
    return set(deletes + swaps + replaces + inserts)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Retrieval miss audit on val (v2 item 2)")
    p.add_argument("--run", default="hybrid_ft_judged_i_s0")
    p.add_argument("--k", type=int, default=100)
    args = p.parse_args(argv)

    queries, qrels = load_split("val")
    run = load_run(args.run, "val")
    lex = LexicalIndex.load()
    corpus = load_corpus(columns=["product_id", "title", "brand", "text"])
    row_of = {pid: i for i, pid in enumerate(corpus["product_id"].to_list())}
    texts, brands = corpus["text"].to_list(), corpus["brand"].to_list()

    # Raw (unstemmed) word frequencies of the corpus titles, for typo detection.
    vocab_counts = (
        corpus.select(pl.col("title").str.to_lowercase().str.extract_all(r"[a-z]{3,}").alias("w"))
        .explode("w")
        .group_by("w")
        .len()
    )
    freq = dict(zip(vocab_counts["w"].to_list(), vocab_counts["len"].to_list(), strict=True))
    frequent = {w for w, c in freq.items() if c >= 20}
    # A brand counts only if >= 20 products carry it and, for one-word brands, the word is not
    # mostly an ordinary word (it appears in titles at most 3x as often as it labels a brand).
    bc = (
        corpus.select(pl.col("brand").str.to_lowercase().str.strip_chars().alias("b"))
        .filter(pl.col("b").str.len_chars().is_between(3, 29))
        .group_by("b")
        .len()
        .filter(pl.col("len") >= 20)
    )
    brand_set = {
        b for b, n in zip(bc["b"].to_list(), bc["len"].to_list(), strict=True)
        if " " in b or freq.get(b, 0) <= 3 * n
    } - {"generic", "unknown", "none", "n/a"}  # fmt: skip

    e = qrels.filter(pl.col("esci_label") == "E").select("query_id", "product_id")
    ranks = run.select("query_id", "product_id", "rank")
    e = e.join(ranks, on=["query_id", "product_id"], how="left")
    missed = e.filter(pl.col("rank").is_null() | (pl.col("rank") > args.k))
    qtext = dict(zip(queries["query_id"].to_list(), queries["query"].to_list(), strict=True))

    rows = []
    for qid, pid, rank in missed.iter_rows():
        q = qtext[qid].lower()
        r = row_of[pid]
        ptext = (texts[r] or "").lower()
        q_ids = lex.query_ids(q)
        p_terms = set(tokenize([ptext])[0])
        q_terms = tokenize([q])[0]
        cov = sum(t in p_terms for t in set(q_terms)) / max(len(set(q_terms)), 1)
        words = WORD_RE.findall(q)
        typo = [w for w in words if w not in freq and (edit1(w) & frequent)]
        nums = [n for n in NUM_RE.findall(q) if n not in ptext]
        qbrands = [b for b in brand_set if f" {b} " in f" {q} "]
        pbrand = (brands[r] or "").lower()
        wrong_brand = (
            bool(qbrands) and pbrand not in qbrands and not any(qb in ptext for qb in qbrands)
        )
        n_tok = len(ptext.split())
        if typo:
            cause = "typo"
        elif nums:
            cause = "number"
        elif wrong_brand:
            cause = "brand"
        elif cov < 1 / 3:
            cause = "no_overlap"
        elif n_tok < 15:
            cause = "thin_text"
        else:
            cause = "ranked_out"
        rows.append({"query_id": qid, "product_id": pid, "rank": rank, "cause": cause, "q_coverage": round(cov, 2),
                     "known_terms": int(q_ids.size), "query": qtext[qid]})  # fmt: skip
    df = pl.DataFrame(rows)
    n_e, n_miss = e.height, missed.height
    by_cause = (
        df.group_by("cause")
        .agg(
            pl.len().alias("missed E pairs"),
            pl.col("query_id").n_unique().alias("queries"),
            (pl.col("rank").is_not_null()).mean().round(2).alias("share within top 1000"),
        )
        .with_columns((pl.col("missed E pairs") / n_miss * 100).round(1).alias("% of misses"))
        .sort("missed E pairs", descending=True)
    )
    examples = (
        df.group_by("cause", maintain_order=True)
        .head(4)
        .select("cause", "query", "product_id", "rank")
    )
    md = [
        f"# Version 2, item 2: retrieval miss audit (val, run `{args.run}`, top {args.k})",
        "",
        f"{n_miss:,} of {n_e:,} exact (E) val pairs ({n_miss / n_e:.1%}) are not in the top {args.k}. "
        "Each is assigned one cause (first match in the order typo, number, brand, no_overlap, thin_text, "
        "ranked_out; definitions in `shopsearch.retrieval.miss_audit`). Generated by "
        "`python -m shopsearch.retrieval.miss_audit`.",
        "",
        to_markdown(by_cause),
        "",
        "Examples (first four per cause):",
        "",
        to_markdown(examples),
        "",
    ]
    out = results_dir() / "v2_item2_miss_audit_us.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
