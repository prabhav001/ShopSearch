"""Step 2a: BM25 over the product text field.

    python -m shopsearch.retrieval.bm25 --locale us --splits train val

Builds a bm25s index of the ``text`` field (title | brand | color | bullets | description) and
writes the top-1000 run of each split. Lucene BM25 (k1 = 1.5, b = 0.75), English stopwords,
Snowball (Porter2) stemming.
"""

from __future__ import annotations

import argparse
import sys
import time

import bm25s
import numpy as np
import polars as pl
import Stemmer

from shopsearch.data import load_split
from shopsearch.retrieval.common import indexes_dir, load_corpus, save_run, topk_to_run

STEMMER = Stemmer.Stemmer("english")


def tokenize(texts: list[str], show_progress: bool = False) -> bm25s.tokenization.Tokenized:
    return bm25s.tokenize(texts, stopwords="en", stemmer=STEMMER, show_progress=show_progress)


class BM25Retriever:
    """bm25s index plus the corpus product ids (row i of the index = product_ids[i])."""

    def __init__(self, model: bm25s.BM25, product_ids: np.ndarray):
        self.model = model
        self.product_ids = product_ids

    @classmethod
    def build(cls, texts: list[str], product_ids: np.ndarray) -> BM25Retriever:
        model = bm25s.BM25(k1=1.5, b=0.75, method="lucene")
        model.index(tokenize(texts, show_progress=True))
        return cls(model, product_ids)

    def save(self, name: str = "bm25", locale: str = "us") -> None:
        d = indexes_dir(locale) / name
        self.model.save(d)
        np.save(d / "product_ids.npy", self.product_ids)

    @classmethod
    def load(cls, name: str = "bm25", locale: str = "us", mmap: bool = False) -> BM25Retriever:
        d = indexes_dir(locale) / name
        model = bm25s.BM25.load(d, mmap=mmap)
        return cls(model, np.load(d / "product_ids.npy", allow_pickle=True))

    def search(
        self, queries: list[str], k: int, n_threads: int = 0, show_progress: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns (doc_idx, scores), each (n_queries, k). Queries with no known token get -1."""
        q_tokens = bm25s.tokenize(
            queries, stopwords="en", stemmer=STEMMER, return_ids=False, show_progress=False
        )
        k = min(k, len(self.product_ids))
        idx, scores = self.model.retrieve(
            q_tokens, k=k, n_threads=n_threads, show_progress=show_progress
        )
        # A query whose tokens are all unknown scores 0 everywhere: mark as no result.
        idx = np.where(scores > 0, idx, -1)
        return idx, scores


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build BM25 index and runs (Step 2a)")
    p.add_argument("--locale", default="us")
    p.add_argument("--splits", nargs="+", default=["train", "val"])
    p.add_argument("--k", type=int, default=1000)
    p.add_argument("--allow-test", action="store_true", help="only for the final evaluation")
    p.add_argument("--reuse-index", action="store_true")
    p.add_argument("--extra", action="store_true", help="run the extra train queries (v2 item 1)")
    args = p.parse_args(argv)

    corpus = load_corpus(args.locale)
    t0 = time.perf_counter()
    if args.reuse_index:
        retriever = BM25Retriever.load(locale=args.locale)
    else:
        retriever = BM25Retriever.build(corpus["text"].to_list(), corpus["product_id"].to_numpy())
        print(f"indexed {corpus.height:,} products in {time.perf_counter() - t0:.0f} s")
        retriever.save(locale=args.locale)

    if args.extra:  # v2 item 1: candidates for the full version's extra train queries
        from shopsearch.data_large import extra_dir

        queries = pl.read_parquet(
            extra_dir(args.locale) / "queries.parquet", columns=["query_id", "query"]
        )
        t0 = time.perf_counter()
        idx, scores = retriever.search(queries["query"].to_list(), k=args.k, n_threads=-1)
        run = topk_to_run(queries["query_id"].to_numpy(), idx, scores, retriever.product_ids)
        path = save_run(run, "bm25", "extra", args.locale)
        print(f"extra: {queries.height:,} queries in {time.perf_counter() - t0:.1f} s -> {path}")
        return 0
    for split in args.splits:
        queries, _ = load_split(split, args.locale, allow_test=args.allow_test)
        t0 = time.perf_counter()
        idx, scores = retriever.search(queries["query"].to_list(), k=args.k, n_threads=-1)
        dt = time.perf_counter() - t0
        run = topk_to_run(queries["query_id"].to_numpy(), idx, scores, retriever.product_ids)
        path = save_run(run, "bm25", split, args.locale)
        print(f"{split}: {queries.height:,} queries in {dt:.1f} s -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
