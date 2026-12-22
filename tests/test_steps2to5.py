"""Unit tests for retrieval fusion, lexical scoring, candidates and the experiment simulator."""

import numpy as np
import polars as pl
import pytest

from shopsearch.experiment.abtest import THETA, ab_moments, team_draft
from shopsearch.ranking.candidates import RANK_MISSING, fuse_lists, with_judged
from shopsearch.ranking.lexical import LexicalIndex
from shopsearch.retrieval.common import topk_to_run
from shopsearch.retrieval.fusion import rrf


def test_rrf_prefers_products_in_both_lists():
    a = pl.DataFrame({"query_id": [1, 1, 1], "product_id": ["x", "y", "z"], "rank": [1, 2, 3]})
    b = pl.DataFrame({"query_id": [1, 1], "product_id": ["y", "w"], "rank": [1, 2]})
    out = rrf([a, b])
    assert out["product_id"].to_list()[0] == "y"
    assert out["rank"].to_list() == [1, 2, 3, 4]
    assert out.height == 4


def test_topk_to_run_drops_padding():
    run = topk_to_run(
        [7, 8],
        np.array([[0, 1], [2, -1]]),
        np.array([[0.9, 0.5], [0.3, 0.0]]),
        np.array(["a", "b", "c"]),
    )
    assert run["product_id"].to_list() == ["a", "b", "c"]
    assert run["rank"].to_list() == [1, 2, 1]


def test_fuse_lists_and_judged_fill():
    bm = pl.DataFrame({"query_id": [1, 1], "product_id": ["a", "b"], "rank": [1, 2]})
    de = pl.DataFrame({"query_id": [1, 1], "product_id": ["b", "c"], "rank": [1, 2]})
    c = fuse_lists(bm, de, n=2)
    assert c["product_id"].to_list() == ["b", "a"]
    assert c.filter(pl.col("product_id") == "a")["rank_dense"].item() == RANK_MISSING
    qrels = pl.DataFrame({"query_id": [1], "product_id": ["z"], "esci_label": ["E"]})
    j = with_judged(c, qrels)
    z = j.filter(pl.col("product_id") == "z")
    assert not z["is_candidate"].item() and z["rank_rrf"].item() == RANK_MISSING


def test_lexical_bm25_orders_by_match():
    corpus = pl.DataFrame(
        {
            "product_id": ["a", "b", "c"],
            "title": ["red running shoes", "blue jeans", "running running socks"],
            "brand": ["nike", None, "puma"],
            "color": ["red", "blue", None],
            "bullets": [None, None, None],
            "description": [None, None, None],
            "text": ["red running shoes nike", "blue jeans", "running running socks puma"],
        }
    )
    idx = LexicalIndex.build(corpus)
    q = idx.query_ids("nike running shoes")
    s = idx.scores("text", np.array([0, 1, 2]), q)
    assert s[0] > s[2] > s[1] == 0
    assert idx.matched("title", np.array([0, 1, 2]), q).tolist() == [2, 0, 1]
    assert idx.scores("text", np.array([0]), idx.query_ids("zzz")).tolist() == [0]


def test_team_draft_is_fair_and_deduplicated():
    rng = np.random.default_rng(0)
    a = [f"p{i}" for i in range(10)]
    b = [f"p{i}" for i in range(5, 15)]
    merged, team = team_draft(a, b, rng)
    assert len(merged) == 10 and len(set(merged)) == 10
    assert abs(sum(team) - (len(team) - sum(team))) <= 1
    same, team2 = team_draft(a, a, rng)
    assert same == a


def test_pbm_moments_match_simulation():
    rng = np.random.default_rng(1)
    a = rng.uniform(0, 0.6, size=(50, 10))
    m = ab_moments(a)
    q = rng.integers(0, 50, 200_000)
    clicks = rng.random((q.size, 10)) < a[q] * THETA
    top3 = clicks[:, :3].sum(1)
    assert m["clicks@3"][0] == pytest.approx(top3.mean(), rel=0.01)
    assert m["clicks@3"][1] == pytest.approx(top3.var(), rel=0.03)
    assert m["any click"][0] == pytest.approx(clicks.any(1).mean(), rel=0.01)
