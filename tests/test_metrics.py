import math

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import ndcg_score

from shopsearch.metrics import (
    ESCI_GAINS,
    dcg,
    ndcg,
    ndcg_per_query,
    rank_run,
    recall_per_query,
)


def test_dcg_by_hand():
    # 1/log2(2) + 0.1/log2(3) + 0.01/log2(4)
    assert dcg([1.0, 0.1, 0.01]) == pytest.approx(1 + 0.1 / math.log2(3) + 0.01 / 2)
    assert dcg([1.0, 0.1, 0.01], k=1) == pytest.approx(1.0)
    assert dcg([]) == 0.0


def test_ndcg_perfect_and_reversed():
    judged = [1.0, 0.1, 0.01, 0.0]
    assert ndcg(judged, judged) == pytest.approx(1.0)
    worst = ndcg(judged[::-1], judged)
    assert 0 < worst < 1


def test_ndcg_missing_relevant_is_penalised():
    # Retriever found only the substitute; the exact product exists in the judgements.
    assert ndcg([0.1], [1.0, 0.1], k=10) == pytest.approx(0.1 / dcg([1.0, 0.1]))


def test_ndcg_empty_ideal():
    assert ndcg([0.0, 0.0], [0.0, 0.0]) == 0.0
    assert math.isnan(ndcg([0.0], [0.0], on_empty="nan"))


@pytest.mark.parametrize("k", [None, 3, 10])
def test_ndcg_matches_sklearn_on_random_lists(k):
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(2, 30))
        gains = rng.choice(list(ESCI_GAINS.values()), size=n)
        if gains.max() == 0:
            continue
        scores = rng.permutation(n).astype(float)  # no ties
        order = np.argsort(-scores)
        ours = ndcg(gains[order], gains, k=k)
        ref = ndcg_score([gains], [scores], k=k)
        assert ours == pytest.approx(ref, abs=1e-12)


def _toy():
    qrels = pl.DataFrame(
        {
            "query_id": [1, 1, 1, 2, 2, 3],
            "product_id": ["a", "b", "c", "d", "e", "f"],
            "esci_label": ["E", "S", "I", "C", "E", "I"],
        }
    )
    run = pl.DataFrame(
        {
            "query_id": [1, 1, 1, 1, 2, 2],
            "product_id": ["x", "b", "a", "c", "e", "d"],  # x is unjudged
            "score": [4.0, 3.0, 2.0, 1.0, 2.0, 1.0],
        }
    )
    return run, qrels


def test_ndcg_per_query_matches_reference():
    run, qrels = _toy()
    got = dict(ndcg_per_query(run, qrels, k=None).iter_rows())
    g = ESCI_GAINS
    assert got[1] == pytest.approx(ndcg([0, g["S"], g["E"], g["I"]], [g["E"], g["S"], g["I"]]))
    assert got[2] == pytest.approx(1.0)
    assert got[3] == 0.0  # only an irrelevant judgement: ideal DCG is 0 -> 0 (trec_eval)
    got10 = dict(ndcg_per_query(run, qrels, k=1).iter_rows())
    assert got10[1] == 0.0  # top-1 is the unjudged product


def test_missing_query_in_run_scores_zero():
    run, qrels = _toy()
    got = dict(ndcg_per_query(run.filter(pl.col("query_id") != 2), qrels).iter_rows())
    assert got[2] == 0.0


def test_rank_run_breaks_ties_by_product_id():
    run = pl.DataFrame(
        {"query_id": [1, 1, 1], "product_id": ["b", "a", "c"], "score": [1.0, 1.0, 2.0]}
    )
    ranked = rank_run(run).sort("rank")
    assert ranked["product_id"].to_list() == ["c", "a", "b"]


def test_recall():
    run, qrels = _toy()
    rec = {r[0]: r[1] for r in recall_per_query(run, qrels, k=2).iter_rows()}
    assert rec[1] == 0.0  # a (the only E) is at rank 3
    assert rec[2] == 1.0
    assert rec[3] is None  # no relevant product: excluded
    rec_es = {
        r[0]: r[1] for r in recall_per_query(run, qrels, k=2, relevant=("E", "S")).iter_rows()
    }
    assert rec_es[1] == pytest.approx(0.5)
