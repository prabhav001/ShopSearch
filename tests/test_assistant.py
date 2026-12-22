"""Assistant plumbing with a mocked LLM and a fake searcher (runs in CI, no models or data)."""

import pytest

from shopsearch.assistant.core import Assistant, check_answer, merge_results
from shopsearch.assistant.llm import MockLLM

CATALOGUE = {
    f"B0000000{i:02d}": {
        "product_id": f"B0000000{i:02d}",
        "title": t,
        "brand": b,
        "color": c,
        "bullets": f"Made of {m}\nGreat value",
    }
    for i, (t, b, c, m) in enumerate(
        [
            ("Trail running shoes for women", "Acme", "black", "mesh"),
            ("Waterproof hiking boots", "Peak", "brown", "leather"),
            ("Lightweight running socks", "Acme", "white", "cotton"),
            ("Insulated water bottle 32 oz", "Hydra", "blue", "stainless steel"),
            ("Phone case for iPhone 12", "Shield", "clear", "silicone"),
        ]
    )
}


class FakeSearcher:
    def search(self, query, k):
        words = set(query.lower().split())
        hits = [c for c in CATALOGUE.values() if words & set(c["title"].lower().split())]
        return [{**c, "score": 1.0} for c in hits[:k]]

    def card(self, pid):
        return CATALOGUE[pid]


REQUESTS = [
    "black running shoes for women", "something waterproof for hiking", "running socks please",
    "a water bottle that keeps drinks cold", "iphone 12 case", "shoes for trail running",
    "hiking boots in brown", "white socks", "32 oz bottle", "clear phone case",
    "running gear", "boots", "case for my phone", "socks for running", "insulated bottle",
    "trail shoes", "waterproof boots for women", "lightweight socks", "phone case iphone", "bottle",
]  # fmt: skip


@pytest.mark.parametrize("request_text", REQUESTS)
def test_twenty_fixed_requests_are_grounded(request_text):
    trace = Assistant(MockLLM("good"), FakeSearcher()).run(request_text)
    assert trace["plan_valid"]
    assert set(trace["cited_ids"]) <= set(trace["shown_ids"])
    assert trace["status"] in ("ok", "regenerated", "fallback")
    for key in ("plan", "search", "answer", "total"):
        assert key in trace["timings_ms"]


def test_hallucinated_id_is_caught_and_falls_back():
    trace = Assistant(MockLLM("hallucinate_id"), FakeSearcher()).run("running shoes")
    assert set(trace["attempts"][0]["check"]["invalid_ids"]) == {"B0NOTREAL0", "card 42"}
    assert trace["status"] == "fallback"
    assert "B0NOTREAL0" not in trace["answer"]


def test_unsupported_attribute_is_caught():
    trace = Assistant(MockLLM("bad_attribute"), FakeSearcher()).run("hiking boots")
    kinds = {u["attribute"] for u in trace["attempts"][0]["check"]["unsupported"]}
    assert {"purple"} <= kinds and "leather" not in kinds  # leather IS in the boots' card
    assert trace["status"] == "fallback"


def test_abstention_when_nothing_found():
    trace = Assistant(MockLLM("abstain"), FakeSearcher()).run("zzzz unknown gadget")
    assert trace["abstained"] and trace["cited_ids"] == []


def test_check_answer_rules():
    cards = list(CATALOGUE.values())
    ok = check_answer("The Acme trail running shoes in black [B000000000] are light.", cards)
    assert ok.ok and ok.n_attributes == 2
    bad = check_answer(
        "The Peak boots [B000000000] are great.", cards
    )  # Peak is another card's brand
    assert not bad.ok and bad.unsupported[0]["kind"] == "brand"
    assert not check_answer("Buy these shoes.", cards).ok  # no citation, no abstention


def test_merge_results_round_robin_dedup():
    a = [{"product_id": "x"}, {"product_id": "y"}]
    b = [{"product_id": "y"}, {"product_id": "z"}]
    assert [c["product_id"] for c in merge_results([a, b])] == ["x", "y", "z"]
