"""Step 1.2: build query splits, judgements and the product corpus for one locale.

    python -m shopsearch.data --locale us

Reads data/raw/ and writes data/processed/<locale>/:

* queries.parquet   query_id, query, split (train|val|test), source, n_tokens, n_judged, n_E..n_I
* qrels.parquet     query_id, product_id, esci_label, split, example_id
* products.parquet  product_id, title, brand, color, bullets, description, text
* manifest.json     settings, counts and input checksums

and a small summary table to results/step1_data_<locale>.md (committed).

Rules: the reduced ("small_version") Task 1 data; ESCI's own train/test split by query; a
validation slice of training queries; nothing is split by row.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from shopsearch.paths import processed_dir, raw_dir, results_dir

EXAMPLES = "shopping_queries_dataset_examples.parquet"
PRODUCTS = "shopping_queries_dataset_products.parquet"
SOURCES = "shopping_queries_dataset_sources.csv"

LABELS = ("E", "S", "C", "I")
TEXT_MAX_CHARS = 2000  # cap on the joined retrieval text; p95 of descriptions alone is ~1,900

# Counts published in the esci-data README (Table 1, reduced version) for a consistency check.
README_COUNTS = {
    "us": {"train": (20_888, 419_653), "test": (8_956, 181_701)},
    "es": {"train": (5_632, 152_891), "test": (2_417, 65_883)},
    "jp": {"train": (7_284, 209_094), "test": (3_123, 88_789)},
}


# ---------------------------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------------------------


def _unescape(s: pl.Series) -> pl.Series:
    return pl.Series([html.unescape(v) if v is not None and "&" in v else v for v in s])


def clean_text(col: str) -> pl.Expr:
    """Strip HTML tags and entities, normalise whitespace; empty strings become null."""
    e = (
        pl.col(col)
        .str.replace_all(r"(?i)<br\s*/?>|</p>|</li>|</h\d>", "\n")
        .str.replace_all(r"<[^>]*>", " ")
        .map_batches(_unescape, return_dtype=pl.String, is_elementwise=True)
        .str.replace_all(" ", " ", literal=True)
        .str.replace_all(r"[ \t\r\f\v]+", " ")
        .str.replace_all(r" ?\n[\s]*", "\n")
        .str.strip_chars()
    )
    return pl.when(e.str.len_chars() > 0).then(e).otherwise(None)


def retrieval_text() -> pl.Expr:
    """One text field per product: title | brand | color | bullets | description (capped)."""
    parts = [
        pl.col(c).str.replace_all("\n", " ; ", literal=True)
        for c in ("title", "brand", "color", "bullets", "description")
    ]
    return pl.concat_str(parts, separator=" | ", ignore_nulls=True).str.slice(0, TEXT_MAX_CHARS)


# ---------------------------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------------------------


def load_examples(raw: Path, locale: str) -> pl.DataFrame:
    return (
        pl.scan_parquet(raw / EXAMPLES)
        .filter((pl.col("small_version") == 1) & (pl.col("product_locale") == locale))
        .select("example_id", "query_id", "query", "product_id", "esci_label", "split")
        .collect()
    )


def assign_splits(examples: pl.DataFrame, val_frac: float, seed: int) -> pl.DataFrame:
    """One row per query with split in {train, val, test}; val = random share of train queries."""
    per_query = examples.group_by("query_id").agg(
        pl.col("query").first(),
        pl.col("split").n_unique().alias("n_splits"),
        pl.col("split").first(),
    )
    if (bad := per_query.filter(pl.col("n_splits") > 1)).height:
        raise ValueError(f"{bad.height} queries have rows in more than one split")
    train_ids = np.sort(per_query.filter(pl.col("split") == "train")["query_id"].to_numpy())
    n_val = round(val_frac * train_ids.size)
    val_ids = np.random.default_rng(seed).choice(train_ids, size=n_val, replace=False)
    return per_query.drop("n_splits").with_columns(
        pl.when(pl.col("query_id").is_in(val_ids.tolist()))
        .then(pl.lit("val"))
        .otherwise(pl.col("split"))
        .alias("split")
    )


def build_queries(
    examples: pl.DataFrame, splits: pl.DataFrame, sources: pl.DataFrame
) -> pl.DataFrame:
    counts = examples.group_by("query_id").agg(
        pl.len().alias("n_judged"),
        *[(pl.col("esci_label") == lab).sum().alias(f"n_{lab}") for lab in LABELS],
    )
    return (
        splits.join(counts, on="query_id", how="left")
        .join(sources, on="query_id", how="left")
        .with_columns(pl.col("query").str.split(" ").list.len().alias("n_tokens"))
        .select(
            "query_id",
            "query",
            "split",
            "source",
            "n_tokens",
            "n_judged",
            *[f"n_{lab}" for lab in LABELS],
        )
        .sort("query_id")
    )


def build_products(raw: Path, locale: str, product_ids: pl.DataFrame) -> pl.DataFrame:
    return (
        pl.scan_parquet(raw / PRODUCTS)
        .filter(pl.col("product_locale") == locale)
        .join(product_ids.lazy(), on="product_id", how="semi")
        .select(
            "product_id",
            clean_text("product_title").alias("title"),
            clean_text("product_brand").alias("brand"),
            clean_text("product_color").alias("color"),
            clean_text("product_bullet_point").alias("bullets"),
            clean_text("product_description").alias("description"),
        )
        .with_columns(retrieval_text().alias("text"))
        .sort("product_id")
        .collect()
    )


def check_integrity(
    examples: pl.DataFrame, queries: pl.DataFrame, products: pl.DataFrame
) -> list[str]:
    """Hard checks; returns human-readable notes. Raises on anything that would corrupt results."""
    notes = []
    dup = examples.group_by("query_id", "product_id").len().filter(pl.col("len") > 1).height
    if dup:
        raise ValueError(f"{dup} duplicate (query_id, product_id) judgements")
    missing = examples.join(products, on="product_id", how="anti").height
    if missing:
        raise ValueError(f"{missing} judgements point to products missing from the product file")
    leak = queries.group_by("query").agg(pl.col("split").n_unique()).filter(pl.col("split") > 1)
    if leak.height:
        raise ValueError(f"{leak.height} query strings occur in more than one split")
    no_title = products.filter(pl.col("title").is_null()).height
    notes.append(f"products without a title after cleaning: {no_title}")
    return notes


def summarise(queries: pl.DataFrame, products: pl.DataFrame) -> pl.DataFrame:
    order = {"train": 0, "val": 1, "test": 2}
    return (
        queries.group_by("split")
        .agg(
            pl.len().alias("queries"),
            pl.col("n_judged").sum().alias("judgements"),
            pl.col("n_judged").mean().round(2).alias("judged_per_query"),
            *[
                (pl.col(f"n_{lab}").sum() / pl.col("n_judged").sum() * 100)
                .round(1)
                .alias(f"{lab}_%")
                for lab in LABELS
            ],
            (pl.col("n_E") == 0).sum().alias("queries_without_E"),
            ((pl.col("n_E") + pl.col("n_S") + pl.col("n_C")) == 0).sum().alias("queries_all_I"),
        )
        .sort(pl.col("split").replace_strict(order, return_dtype=pl.Int8))
    )


def to_markdown(df: pl.DataFrame) -> str:
    cols = df.columns
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in df.iter_rows():
        cells = [
            f"{v:,}" if isinstance(v, int) else f"{v:.2f}" if isinstance(v, float) else str(v)
            for v in row
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def load_split(
    split: str, locale: str = "us", allow_test: bool = False
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Queries and judgements of one split, as written by ``main``.

    Test queries are for scoring a final model once. Tuning code never passes allow_test=True.
    """
    if split not in ("train", "val", "test"):
        raise ValueError(f"unknown split {split!r}")
    if split == "test" and not allow_test:
        raise PermissionError("test split is reserved for final models: pass allow_test=True")
    d = processed_dir(locale)
    queries = pl.read_parquet(d / "queries.parquet").filter(pl.col("split") == split)
    qrels = pl.read_parquet(d / "qrels.parquet").filter(pl.col("split") == split)
    return queries, qrels


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build ESCI splits and corpus (Step 1)")
    p.add_argument("--locale", default="us", choices=["us", "es", "jp"])
    p.add_argument("--val-frac", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    raw, out = raw_dir(), processed_dir(args.locale)
    out.mkdir(parents=True, exist_ok=True)

    examples = load_examples(raw, args.locale)
    sources = pl.read_csv(raw / SOURCES, schema_overrides={"query_id": pl.Int64})
    splits = assign_splits(examples, args.val_frac, args.seed)
    queries = build_queries(examples, splits, sources)
    products = build_products(raw, args.locale, examples.select("product_id").unique())
    notes = check_integrity(examples, queries, products)

    # Drop ESCI's own split column first: the queries table carries the train/val/test split.
    qrels = (
        examples.drop("split")
        .join(queries.select("query_id", "split"), on="query_id")
        .select("query_id", "product_id", "esci_label", "split", "example_id")
    )
    per_split = qrels.group_by("split").agg(pl.col("query_id").n_unique().alias("n"))
    expected = queries.group_by("split").len("n")
    if not per_split.sort("split").equals(expected.sort("split").cast({"n": pl.UInt32})):
        raise ValueError(f"qrels and queries disagree on splits: {per_split} vs {expected}")
    queries.write_parquet(out / "queries.parquet")
    qrels.sort("query_id", "product_id").write_parquet(out / "qrels.parquet")
    products.write_parquet(out / "products.parquet")

    # Consistency with the README's published counts (ESCI train = our train + val).
    readme = README_COUNTS[args.locale]
    ours = {
        "train": queries.filter(pl.col("split") != "test"),
        "test": queries.filter(pl.col("split") == "test"),
    }
    for split, (nq, nj) in readme.items():
        got = (ours[split].height, int(ours[split]["n_judged"].sum()))
        if got != (nq, nj):
            raise ValueError(f"{split}: got {got}, README says {(nq, nj)}")
    notes.append("query and judgement counts match the esci-data README (Table 1)")

    summary = summarise(queries, products)
    by_source = (
        queries.group_by("source", "split")
        .len()
        .pivot(on="split", index="source", values="len")
        .fill_null(0)
        .select("source", "train", "val", "test")
        .sort("test", descending=True)
    )
    manifest = {
        "locale": args.locale,
        "version": "small (Task 1)",
        "val_frac": args.val_frac,
        "seed": args.seed,
        "corpus_products": products.height,
        "text_max_chars": TEXT_MAX_CHARS,
        "splits": {r["split"]: r["queries"] for r in summary.iter_rows(named=True)},
        "notes": notes,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    md = [
        f"# Step 1 data summary ({args.locale.upper()} locale, reduced Task 1 version)",
        "",
        f"Validation = {args.val_frac:.0%} of ESCI training queries (seed {args.seed}). "
        f"Corpus = every {args.locale.upper()} product judged for at least one query in this "
        f"version: **{products.height:,} products**. Generated by `python -m shopsearch.data`.",
        "",
        to_markdown(summary),
        "",
        "Queries by source (the dataset's `sources.csv`):",
        "",
        to_markdown(by_source),
        "",
        *[f"- {n}" for n in notes],
        "",
    ]
    results_dir().mkdir(exist_ok=True)
    (results_dir() / f"step1_data_{args.locale}.md").write_text("\n".join(md))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
