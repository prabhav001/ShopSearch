"""Per-field BM25 term-weight matrices for scoring arbitrary (query, product) pairs.

    python -m shopsearch.ranking.lexical --locale us

Retrieval (bm25s) scores a query against the whole corpus. Ranking needs the opposite: scores
for ~100 given products, and for judged products that retrieval never returned. So for each
field we store a CSR matrix W (products x vocabulary) of Lucene BM25 term weights:

    W[d, t] = idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * len(d) / avglen))

and BM25(q, d) = sum of W[d, t] over the query's unique terms: a sparse slice, well under a
millisecond for 100 products. Same tokenizer as retrieval (lowercase, English stopwords,
Snowball stemmer). The same matrices give term-overlap features (W > 0).
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import bm25s
import numpy as np
import scipy.sparse as sp

from shopsearch.retrieval.bm25 import STEMMER
from shopsearch.retrieval.common import indexes_dir, load_corpus

FIELDS = ("title", "brand", "color", "bullets", "description", "text")
K1, B = 1.5, 0.75


def tokenize(texts: list[str | None]) -> list[list[str]]:
    clean = [t or "" for t in texts]
    return bm25s.tokenize(
        clean, stopwords="en", stemmer=STEMMER, return_ids=False, show_progress=False
    )


class Vocab:
    def __init__(self, tokens: dict[str, int] | None = None):
        self.ids: dict[str, int] = tokens or {}

    def add_docs(self, docs: list[list[str]]) -> None:
        for doc in docs:
            for t in doc:
                if t not in self.ids:
                    self.ids[t] = len(self.ids)

    def lookup(self, tokens: list[str]) -> np.ndarray:
        """Unique known token ids, in first-seen order."""
        seen: dict[int, None] = {}
        for t in tokens:
            i = self.ids.get(t)
            if i is not None:
                seen[i] = None
        return np.fromiter(seen.keys(), dtype=np.int64, count=len(seen))


def tf_matrix(docs: list[list[str]], vocab: Vocab) -> sp.csr_matrix:
    indptr = [0]
    indices: list[int] = []
    for doc in docs:
        indices.extend(vocab.ids[t] for t in doc)
        indptr.append(len(indices))
    data = np.ones(len(indices), dtype=np.float32)
    m = sp.csr_matrix(
        (data, np.asarray(indices, dtype=np.int64), np.asarray(indptr, dtype=np.int64)),
        shape=(len(docs), len(vocab.ids)),
    )
    m.sum_duplicates()  # repeated tokens -> term frequency
    return m


def bm25_weights(tf: sp.csr_matrix) -> sp.csr_matrix:
    n_docs = tf.shape[0]
    doc_len = np.asarray(tf.sum(axis=1)).ravel()
    avg = doc_len.mean() if doc_len.mean() > 0 else 1.0
    df = np.bincount(tf.indices, minlength=tf.shape[1])
    idf = np.log1p((n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
    w = tf.copy().astype(np.float32)
    rows = np.repeat(np.arange(n_docs), np.diff(tf.indptr))
    norm = K1 * (1 - B + B * doc_len[rows] / avg)
    w.data = idf[w.indices] * w.data * (K1 + 1) / (w.data + norm.astype(np.float32))
    return w


class LexicalIndex:
    """Field matrices + vocabulary, aligned with corpus row order (sorted product_id)."""

    def __init__(
        self, vocab: Vocab, weights: dict[str, sp.csr_matrix], lengths: dict[str, np.ndarray]
    ):
        self.vocab = vocab
        self.w = weights
        self.len = lengths

    @classmethod
    def build(cls, corpus) -> LexicalIndex:
        vocab = Vocab()
        toks = {}
        for f in FIELDS:
            t0 = time.perf_counter()
            toks[f] = tokenize(corpus[f].to_list())
            vocab.add_docs(toks[f])
            print(f"tokenized {f} in {time.perf_counter() - t0:.0f} s")
        weights, lengths = {}, {}
        for f in FIELDS:
            tf = tf_matrix(toks[f], vocab)
            lengths[f] = np.asarray(tf.sum(axis=1)).ravel().astype(np.int32)
            weights[f] = bm25_weights(tf)
        return cls(vocab, weights, lengths)

    def save(self, locale: str = "us") -> None:
        d = indexes_dir(locale) / "lexical"
        d.mkdir(parents=True, exist_ok=True)
        for f, m in self.w.items():
            sp.save_npz(d / f"w_{f}.npz", m, compressed=False)
        np.savez(d / "lengths.npz", **self.len)
        (d / "vocab.json").write_text(json.dumps(self.vocab.ids))

    @classmethod
    def load(cls, locale: str = "us") -> LexicalIndex:
        d = indexes_dir(locale) / "lexical"
        weights = {f: sp.load_npz(d / f"w_{f}.npz").tocsr() for f in FIELDS}
        lengths = dict(np.load(d / "lengths.npz"))
        vocab = Vocab(json.loads((d / "vocab.json").read_text()))
        return cls(vocab, weights, lengths)

    def query_ids(self, query: str) -> np.ndarray:
        return self.vocab.lookup(tokenize([query])[0])

    def scores(self, field: str, rows: np.ndarray, q_ids: np.ndarray) -> np.ndarray:
        """BM25 of one query against the given corpus rows."""
        if q_ids.size == 0:
            return np.zeros(len(rows), dtype=np.float32)
        sub = self.w[field][rows][:, q_ids]
        return np.asarray(sub.sum(axis=1)).ravel()

    def matched(self, field: str, rows: np.ndarray, q_ids: np.ndarray) -> np.ndarray:
        """Number of the query's unique terms present in the field."""
        if q_ids.size == 0:
            return np.zeros(len(rows), dtype=np.float32)
        sub = self.w[field][rows][:, q_ids]
        return np.asarray((sub > 0).sum(axis=1)).ravel().astype(np.float32)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build per-field BM25 matrices (Step 3)")
    p.add_argument("--locale", default="us")
    args = p.parse_args(argv)
    corpus = load_corpus(args.locale, ["product_id", *FIELDS])
    idx = LexicalIndex.build(corpus)
    idx.save(args.locale)
    print({f: m.nnz for f, m in idx.w.items()}, "vocab", len(idx.vocab.ids))
    return 0


if __name__ == "__main__":
    sys.exit(main())
