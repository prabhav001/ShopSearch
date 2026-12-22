"""Hand-built features for LambdaMART (Step 3a).

    python -m shopsearch.ranking.features --dense dense_ft --splits train val

Features use only the query text, the product text and the retrieval lists. None uses a
judgement, example_id or anything computed over a query's judged set, so the values are the same
for a judged product and for an unjudged candidate, offline and in the service.

Writes ``runs/<locale>/features_<split>.parquet``: query_id, product_id, esci_label (null =
unjudged), is_candidate, and the FEATURES columns.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time

import numpy as np
import polars as pl

from shopsearch.data import load_split
from shopsearch.ranking.candidates import candidates, with_judged
from shopsearch.ranking.lexical import LexicalIndex
from shopsearch.retrieval.common import indexes_dir, load_corpus, runs_dir
from shopsearch.retrieval.dense import encode_queries, load_encoder

FEATURES = [
    # retrieval scores and ranks
    "bm25_text", "bm25_title", "bm25_brand", "bm25_color", "bm25_bullets", "bm25_desc",
    "dense_cos", "rank_bm25", "rank_dense", "rank_rrf",
    # lexical overlap
    "qcov_title", "qcov_text", "qcov_brand", "qcov_bullets", "all_q_in_title", "title_jaccard",
    "brand_in_query", "color_in_query", "qnum_in_title", "qnum_in_text",
    # product
    "title_len", "n_bullets", "has_desc", "has_brand", "has_color", "text_len",
    # query
    "q_len", "q_chars", "q_has_num", "q_has_unit", "q_has_brand", "q_has_negation",
]  # fmt: skip

NUM_RE = re.compile(r"\d+(?:\.\d+)?")
UNIT_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:oz|ounce|lb|lbs|pound|inch|in|ft|feet|cm|mm|m|gb|tb|mb|mah|w|watt|v|"
    r"volt|ml|l|liter|litre|gallon|pack|pk|count|ct|pcs|piece|x|qt|quart|g|kg|mg|hz|k)\b"
)
NEG_RE = re.compile(r"\b(?:not|no|without|non|free|except|excluding)\b")
WORD_RE = re.compile(r"\w+")
MIN_BRAND_PRODUCTS = 20


def _numbers(s: str | None) -> set[str]:
    return set(NUM_RE.findall(s.lower())) if s else set()


class FeatureBuilder:
    """Everything needed to compute FEATURES for (query, candidate product) pairs."""

    def __init__(self, lex: LexicalIndex, emb: np.ndarray, products: pl.DataFrame):
        self.lex = lex
        self.emb = emb
        self.pid_to_row = {p: i for i, p in enumerate(products["product_id"].to_list())}
        self.titles = products["title"].to_list()
        self.texts = products["text"].to_list()
        bullets = products["bullets"]
        self.n_bullets = (
            (bullets.str.count_matches("\n").fill_null(-1) + 1).to_numpy().astype(np.float32)
        )
        self.has_desc = products["description"].is_not_null().to_numpy().astype(np.float32)
        self.has_brand = products["brand"].is_not_null().to_numpy().astype(np.float32)
        self.has_color = products["color"].is_not_null().to_numpy().astype(np.float32)
        self.text_len = lex.len["text"].astype(np.float32)
        self.title_len = lex.len["title"].astype(np.float32)
        self.brand_len = lex.len["brand"].astype(np.float32)
        self.color_len = lex.len["color"].astype(np.float32)
        self.title_uniq = np.diff(lex.w["title"].indptr).astype(np.float32)
        brands = (
            products.select(pl.col("brand").str.to_lowercase().str.strip_chars())
            .filter(pl.col("brand").str.len_chars() >= 2)
            .group_by("brand")
            .len()
            .filter(pl.col("len") >= MIN_BRAND_PRODUCTS)
        )
        self.known_brands = set(brands["brand"].to_list()) - {"generic", "unknown", "n/a", "na"}

    @classmethod
    def load(cls, dense_name: str, locale: str = "us") -> FeatureBuilder:
        lex = LexicalIndex.load(locale)
        emb = np.load(indexes_dir(locale) / dense_name / "emb.npy", mmap_mode="r")
        products = load_corpus(
            locale, ["product_id", "title", "brand", "color", "bullets", "description", "text"]
        )
        return cls(lex, emb, products)

    def query_features(self, query: str) -> dict[str, float]:
        ql = query.lower()
        words = WORD_RE.findall(ql)
        grams = {" ".join(words[i : i + n]) for n in (1, 2, 3) for i in range(len(words) - n + 1)}
        return {
            "q_chars": float(len(query)),
            "q_has_num": float(bool(NUM_RE.search(ql))),
            "q_has_unit": float(bool(UNIT_RE.search(ql))),
            "q_has_brand": float(bool(grams & self.known_brands)),
            "q_has_negation": float(bool(NEG_RE.search(ql))),
        }

    def for_query(
        self, query: str, q_emb: np.ndarray, product_ids: list[str], ranks: np.ndarray
    ) -> np.ndarray:
        """Feature matrix (n_products, len(FEATURES)) for one query. ranks: (n, 3) bm25/dense/rrf."""
        rows = np.fromiter(
            (self.pid_to_row[p] for p in product_ids), dtype=np.int64, count=len(product_ids)
        )
        lex = self.lex
        q_ids = lex.query_ids(query)
        nq = max(len(q_ids), 1)
        f = {}
        for name, field in (
            ("text", "text"),
            ("title", "title"),
            ("brand", "brand"),
            ("color", "color"),
            ("bullets", "bullets"),
            ("desc", "description"),
        ):
            f[f"bm25_{name}"] = lex.scores(field, rows, q_ids)
        f["dense_cos"] = np.asarray(self.emb[rows] @ q_emb, dtype=np.float32)
        f["rank_bm25"], f["rank_dense"], f["rank_rrf"] = (
            ranks[:, i].astype(np.float32) for i in range(3)
        )
        m_title = lex.matched("title", rows, q_ids)
        m_brand = lex.matched("brand", rows, q_ids)
        m_color = lex.matched("color", rows, q_ids)
        f["qcov_title"] = m_title / nq
        f["qcov_text"] = lex.matched("text", rows, q_ids) / nq
        f["qcov_brand"] = m_brand / nq
        f["qcov_bullets"] = lex.matched("bullets", rows, q_ids) / nq
        f["all_q_in_title"] = ((m_title >= len(q_ids)) & (len(q_ids) > 0)).astype(np.float32)
        f["title_jaccard"] = m_title / np.maximum(nq + self.title_uniq[rows] - m_title, 1)
        # Share of the product's brand / colour terms that the query mentions (-1: field empty).
        # Approximation: matched query terms over the field's length (both deduplicated in practice).
        bl, cl = self.brand_len[rows], self.color_len[rows]
        f["brand_in_query"] = np.where(bl > 0, np.minimum(m_brand / np.maximum(bl, 1), 1), -1)
        f["color_in_query"] = np.where(cl > 0, np.minimum(m_color / np.maximum(cl, 1), 1), -1)
        qn = _numbers(query)
        if qn:
            f["qnum_in_title"] = np.array(
                [len(qn & _numbers(self.titles[r])) / len(qn) for r in rows], dtype=np.float32
            )
            f["qnum_in_text"] = np.array(
                [len(qn & _numbers(self.texts[r])) / len(qn) for r in rows], dtype=np.float32
            )
        else:
            f["qnum_in_title"] = f["qnum_in_text"] = np.full(len(rows), -1.0, dtype=np.float32)
        f["title_len"] = self.title_len[rows]
        f["n_bullets"] = self.n_bullets[rows]
        f["has_desc"] = self.has_desc[rows]
        f["has_brand"] = self.has_brand[rows]
        f["has_color"] = self.has_color[rows]
        f["text_len"] = self.text_len[rows]
        f["q_len"] = np.full(len(rows), float(len(q_ids)), dtype=np.float32)
        for k, v in self.query_features(query).items():
            f[k] = np.full(len(rows), v, dtype=np.float32)
        return np.column_stack([np.asarray(f[name], dtype=np.float32) for name in FEATURES])


def query_embeddings(
    dense_name: str, queries: pl.DataFrame, locale: str = "us", device: str | None = None
) -> np.ndarray:
    meta = json.loads((indexes_dir(locale) / dense_name / "meta.json").read_text())
    enc = load_encoder(meta["model"], device=device)
    if device == "cpu":
        enc.float()
    return encode_queries(enc, queries["query"].to_list(), meta["prompt"])


def build_split(
    builder: FeatureBuilder,
    dense_name: str,
    split: str,
    locale: str = "us",
    allow_test: bool = False,
    device: str | None = None,
) -> pl.DataFrame:
    queries, qrels = load_split(split, locale, allow_test=allow_test)
    pairs = with_judged(candidates(split, dense_name, locale), qrels)
    q_emb = query_embeddings(dense_name, queries, locale, device)
    q_index = {q: i for i, q in enumerate(queries["query_id"].to_list())}
    q_text = dict(zip(queries["query_id"].to_list(), queries["query"].to_list(), strict=True))
    blocks = []
    t0 = time.perf_counter()
    for (qid,), g in pairs.group_by(["query_id"], maintain_order=True):
        ranks = g.select("rank_bm25", "rank_dense", "rank_rrf").to_numpy()
        x = builder.for_query(q_text[qid], q_emb[q_index[qid]], g["product_id"].to_list(), ranks)
        blocks.append(x)
    x = np.concatenate(blocks)
    print(f"{split}: features for {pairs.height:,} pairs in {time.perf_counter() - t0:.0f} s")
    feats = pl.DataFrame(x, schema=FEATURES)
    return pl.concat(
        [
            pairs.select("query_id", "product_id", "esci_label", "is_candidate", "rank_rrf"),
            feats.drop("rank_rrf"),
        ],
        how="horizontal",
    )


def build_crossfit_train(dense_name: str, locale: str = "us") -> pl.DataFrame:
    """Train features whose dense signals are out-of-sample: queries of fold A get rank_dense /
    dense_cos (and their candidate list) from the model trained on fold B, and vice versa."""
    from shopsearch.retrieval.finetune import fold_ids

    parts = []
    for fold, other in (("A", "B"), ("B", "A")):
        name = f"{dense_name}_fold{other}"
        builder = FeatureBuilder.load(name, locale)
        df = build_split(builder, name, "train", locale)
        parts.append(df.filter(pl.col("query_id").is_in(list(fold_ids(fold, locale)))))
    return pl.concat(parts).sort("query_id", "product_id")


def features_path(split: str, locale: str = "us"):
    return runs_dir(locale) / f"features_{split}.parquet"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build LambdaMART features (Step 3a)")
    p.add_argument("--dense", default="dense_ft")
    p.add_argument("--splits", nargs="+", default=["train", "val"])
    p.add_argument("--locale", default="us")
    p.add_argument("--device", default=None)
    p.add_argument("--allow-test", action="store_true", help="only for the final evaluation")
    p.add_argument(
        "--crossfit", action="store_true", help="write features_train_cf from the fold models"
    )
    args = p.parse_args(argv)
    if args.crossfit:
        df = build_crossfit_train(args.dense, args.locale)
        df.write_parquet(features_path("train_cf", args.locale))
        print("train_cf", df.shape)
        return 0
    builder = FeatureBuilder.load(args.dense, args.locale)
    for split in args.splits:
        df = build_split(
            builder, args.dense, split, args.locale, allow_test=args.allow_test, device=args.device
        )
        df.write_parquet(features_path(split, args.locale))
        print(split, df.shape, df.filter(pl.col("is_candidate")).height, "candidate rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
