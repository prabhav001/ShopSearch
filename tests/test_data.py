import polars as pl
import pytest

from shopsearch.data import assign_splits, clean_text, retrieval_text


def test_clean_text_strips_html_entities_and_blank():
    df = pl.DataFrame(
        {"x": ["<p><b>Hi</b> &amp; bye</p><p>next</p>", "&#11088; a  b ", "  ", None]}
    )
    out = df.select(clean_text("x"))["x"].to_list()
    assert out[0] == "Hi & bye\nnext"
    assert out[1] == "⭐ a b"
    assert out[2] is None and out[3] is None


def test_retrieval_text_joins_and_skips_nulls():
    cols = {
        "title": ["T"],
        "brand": [None],
        "color": ["red"],
        "bullets": ["a\nb"],
        "description": [None],
    }
    df = pl.DataFrame(cols, schema={c: pl.String for c in cols})
    assert df.select(retrieval_text())["title"].item() == "T | red | a ; b"


def _examples():
    rows = []
    for q in range(100):
        split = "test" if q >= 80 else "train"
        rows += [(q, f"query {q}", f"p{q}{i}", "E", split) for i in range(3)]
    return pl.DataFrame(
        rows, schema=["query_id", "query", "product_id", "esci_label", "split"], orient="row"
    )


def test_assign_splits_by_query_and_reproducible():
    ex = _examples()
    s1 = assign_splits(ex, val_frac=0.1, seed=0)
    assert s1.height == 100  # one row per query
    counts = dict(s1.group_by("split").len().iter_rows())
    assert counts == {"train": 72, "val": 8, "test": 20}
    assert assign_splits(ex, 0.1, 0).sort("query_id").equals(s1.sort("query_id"))
    assert not assign_splits(ex, 0.1, 1).sort("query_id").equals(s1.sort("query_id"))


def test_assign_splits_rejects_query_in_two_splits():
    ex = _examples().with_columns(
        pl.when((pl.col("query_id") == 0) & (pl.col("product_id") == "p00"))
        .then(pl.lit("test"))
        .otherwise(pl.col("split"))
        .alias("split")
    )
    with pytest.raises(ValueError):
        assign_splits(ex, 0.1, 0)
