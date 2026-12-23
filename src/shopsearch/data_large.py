"""Version 2, item 1: extra training data from the full ("large") ESCI version.

    python -m shopsearch.data_large --locale us

The reduced Task 1 version (Step 1) keeps the harder queries. The full version adds many more
train queries of the same locale. This module takes every full-version *train* query that is not
already in the reduced version, and writes them as an extra training set:

* ``extra/queries.parquet``  query_id, query, source, n_tokens, n_judged, n_E..n_I
* ``extra/qrels.parquet``    query_id, product_id, esci_label
* ``extra/products.parquet`` cleaned text of judged products that are NOT in the evaluation corpus
* ``extra/manifest.json``    counts and the leakage checks

and a summary to results/v2_item1_data_<locale>.md.

Val, test and the 482,105-product evaluation corpus are untouched. Leakage rules, each checked
and counted: no extra query id is in the reduced version (any split) or in the full version's
test split, and no extra query *string* equals a val or test query string (case and whitespace
folded). The full version's labels are much easier (mostly E); docs/PROGRESS.md D30 says how
training uses them.
"""

from __future__ import annotations

import argparse
import json
import sys

import polars as pl

from shopsearch.data import EXAMPLES, LABELS, SOURCES, build_products, to_markdown
from shopsearch.paths import processed_dir, raw_dir, results_dir


def extra_dir(locale: str = "us"):
    d = processed_dir(locale) / "extra"
    d.mkdir(parents=True, exist_ok=True)
    return d


def norm(col: str) -> pl.Expr:
    return pl.col(col).str.to_lowercase().str.replace_all(r"\s+", " ").str.strip_chars()


def select_extra(full: pl.DataFrame, reduced_queries: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """full: the full version's examples for one locale. Returns (extra examples, check counts)."""
    reduced_ids = reduced_queries["query_id"].to_list()
    held_out = reduced_queries.filter(pl.col("split") != "train")
    held_strings = held_out.select(norm("query").alias("q"))["q"].to_list()
    test_ids = full.filter(pl.col("split") == "test")["query_id"].unique().to_list()

    train = full.filter(pl.col("split") == "train")
    checks = {"full_train_queries": train["query_id"].n_unique()}
    step = train.filter(~pl.col("query_id").is_in(reduced_ids))
    checks["not_in_reduced"] = step["query_id"].n_unique()
    step2 = step.filter(~pl.col("query_id").is_in(test_ids))
    checks["dropped_also_in_full_test"] = checks["not_in_reduced"] - step2["query_id"].n_unique()
    step3 = step2.filter(~norm("query").is_in(held_strings))
    checks["dropped_string_equals_val_or_test"] = (
        step2["query_id"].n_unique() - step3["query_id"].n_unique()
    )
    dup = step3.group_by("query_id", "product_id").len().filter(pl.col("len") > 1).height
    if dup:
        raise ValueError(f"{dup} duplicate (query_id, product_id) judgements in the extra set")
    checks["extra_queries"] = step3["query_id"].n_unique()
    checks["extra_judgements"] = step3.height
    return step3, checks


def build_extra_queries(extra: pl.DataFrame, sources: pl.DataFrame) -> pl.DataFrame:
    counts = extra.group_by("query_id").agg(
        pl.col("query").first(),
        pl.len().alias("n_judged"),
        *[(pl.col("esci_label") == lab).sum().alias(f"n_{lab}") for lab in LABELS],
    )
    return (
        counts.join(sources, on="query_id", how="left")
        .with_columns(pl.col("query").str.split(" ").list.len().alias("n_tokens"))
        .select(
            "query_id", "query", "source", "n_tokens", "n_judged", *[f"n_{lab}" for lab in LABELS]
        )
        .sort("query_id")
    )


def load_extra(locale: str = "us") -> tuple[pl.DataFrame, pl.DataFrame]:
    """(queries, qrels) of the extra train set; qrels has a ``split`` column = "extra"."""
    d = extra_dir(locale)
    queries = pl.read_parquet(d / "queries.parquet").with_columns(pl.lit("extra").alias("split"))
    qrels = pl.read_parquet(d / "qrels.parquet").with_columns(pl.lit("extra").alias("split"))
    return queries, qrels


def training_products(
    locale: str = "us", columns: tuple[str, ...] = ("product_id", "text")
) -> pl.DataFrame:
    """Product text for training: the evaluation corpus plus the extra judged products.
    Retrieval and evaluation keep using the corpus alone (retrieval.common.load_corpus)."""
    corpus = pl.read_parquet(processed_dir(locale) / "products.parquet", columns=list(columns))
    extra = pl.read_parquet(extra_dir(locale) / "products.parquet", columns=list(columns))
    return pl.concat([corpus, extra]).unique("product_id", keep="first").sort("product_id")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Extra training data from the full ESCI version (v2 item 1)"
    )
    p.add_argument("--locale", default="us", choices=["us", "es", "jp"])
    args = p.parse_args(argv)
    raw, out = raw_dir(), extra_dir(args.locale)

    full = (
        pl.scan_parquet(raw / EXAMPLES)
        .filter(pl.col("product_locale") == args.locale)
        .select("query_id", "query", "product_id", "esci_label", "split")
        .collect()
    )
    reduced = pl.read_parquet(
        processed_dir(args.locale) / "queries.parquet", columns=["query_id", "query", "split"]
    )
    extra, checks = select_extra(full, reduced)

    sources = pl.read_csv(raw / SOURCES, schema_overrides={"query_id": pl.Int64})
    queries = build_extra_queries(extra, sources)
    qrels = extra.select("query_id", "product_id", "esci_label").sort("query_id", "product_id")

    corpus_ids = pl.read_parquet(
        processed_dir(args.locale) / "products.parquet", columns=["product_id"]
    )
    new_ids = qrels.select("product_id").unique().join(corpus_ids, on="product_id", how="anti")
    products = build_products(raw, args.locale, new_ids)
    missing = new_ids.height - products.height
    if missing:
        raise ValueError(f"{missing} extra judged products are missing from the product file")
    checks["extra_products_outside_corpus"] = products.height
    checks["extra_judgements_in_corpus"] = qrels.join(
        corpus_ids, on="product_id", how="semi"
    ).height

    queries.write_parquet(out / "queries.parquet")
    qrels.write_parquet(out / "qrels.parquet")
    products.write_parquet(out / "products.parquet")

    dist = qrels["esci_label"].value_counts(normalize=True).sort("esci_label")
    label_share = {
        r["esci_label"]: round(100 * r["proportion"], 1) for r in dist.iter_rows(named=True)
    }
    (out / "manifest.json").write_text(
        json.dumps(
            {"locale": args.locale, "checks": checks, "label_share_%": label_share}, indent=2
        )
    )

    rows = pl.DataFrame({"check": list(checks), "value": [f"{v:,}" for v in checks.values()]})
    md = [
        f"# Version 2, item 1: extra training data ({args.locale.upper()}, full ESCI version)",
        "",
        "Full-version train queries that are not in the reduced version, after the leakage checks. "
        "Val, test and the evaluation corpus are unchanged. Generated by `python -m shopsearch.data_large`.",
        "",
        to_markdown(rows),
        "",
        "Label shares of the extra judgements (%): "
        + ", ".join(f"{k} {v}" for k, v in label_share.items())
        + " (reduced version train: E 43.3, S 35.2, C 4.5, I 17.0).",
        "",
    ]
    (results_dir() / f"v2_item1_data_{args.locale}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
