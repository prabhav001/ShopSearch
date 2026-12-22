"""The assistant: plan -> search -> answer -> check in code -> regenerate once -> fallback.

1. Plan: the LLM rewrites the request into 1-3 search queries, returned as JSON and validated
   against ``Plan`` (pydantic). Invalid JSON or schema -> the request itself is the one query.
2. Search: every query runs through the full ShopSearch pipeline; lists are merged round-robin
   by rank (deduplicated) and the top 10 become product cards.
3. Answer: the LLM sees only those cards and must cite [product_id] after each recommendation,
   or say it could not find a match.
4. Post-check (code, not the LLM): every cited id must be in the shown set, and every colour,
   material or brand stated in a sentence must appear in the text of a product that sentence
   cites. Failure -> regenerate once with the problems listed; failure again -> a plain list of
   the top 3 results (no generated claims).

Every request produces a trace (dict) with the plan, queries, shown ids, each attempt, check
results, the final answer, per-stage timings and token counts.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, Field, ValidationError

PROMPTS = Path(__file__).parent / "prompts"
PROMPT_VERSION = "v2"  # v1 put product ids in the cards; the 1.5B model copied titles instead (D27)
N_CARDS = 10
MAX_BULLETS = 3
BULLET_CHARS = 160

CITE_RE = re.compile(r"\[([A-Z0-9]{10})\]")
ABSTAIN_RE = re.compile(
    r"\b(couldn'?t|could not|can'?t|cannot|unable to) find\b|\bno (good )?match", re.I
)
COLOURS = {
    "black", "white", "red", "blue", "green", "yellow", "pink", "purple", "orange", "brown", "grey",
    "gray", "silver", "gold", "beige", "navy", "teal", "maroon", "ivory", "tan", "khaki", "turquoise",
    "rose", "burgundy", "olive", "charcoal", "cream", "clear", "transparent", "multicolor", "lavender",
}  # fmt: skip
MATERIALS = {
    "leather", "cotton", "wool", "silk", "polyester", "nylon", "plastic", "metal", "steel", "stainless",
    "aluminum", "aluminium", "wood", "wooden", "bamboo", "glass", "ceramic", "rubber", "silicone",
    "linen", "denim", "suede", "canvas", "velvet", "fleece", "mesh", "titanium", "copper", "brass",
    "acrylic", "foam", "cashmere", "porcelain", "carbon",
}  # fmt: skip
WORD_RE = re.compile(r"[a-z0-9]+(?:['-][a-z0-9]+)*")


class Plan(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=3)


PLAN_SCHEMA = {
    "type": "object",
    "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
    "required": ["queries"],
    "additionalProperties": False,
}


class Searcher(Protocol):
    def search(self, query: str, k: int) -> list[dict]: ...  # product_id, title, brand, color
    def card(self, product_id: str) -> dict: ...  # + bullets


class PipelineSearcher:
    """Adapter from serve.Pipeline to the Searcher protocol."""

    def __init__(self, pipeline):
        self.p = pipeline
        self.last_timings: dict[str, float] = {}

    def search(self, query: str, k: int) -> list[dict]:
        res = self.p.search(query, k=k)
        self.last_timings = res.timings_ms
        return res.products

    def card(self, product_id: str) -> dict:
        return self.p.card(product_id)


def prompt(name: str, version: str = PROMPT_VERSION, **kw) -> str:
    text = (PROMPTS / f"{name}_{version}.txt").read_text(encoding="utf-8")
    for k, v in kw.items():
        text = text.replace("{" + k + "}", v)
    return text


def format_cards(cards: list[dict], numbered: bool = True) -> str:
    """Cards for the answer prompt. Numbered (v2): the model cites [n], which code maps back to
    the product id; small models copy short numbers far more reliably than 10-character ids."""
    out = []
    for i, c in enumerate(cards, 1):
        out.append(
            f"[{i}] {c['title'] or ''}" if numbered else f"[{c['product_id']}] {c['title'] or ''}"
        )
        meta = " | ".join(f"{k}: {c[k]}" for k in ("brand", "color") if c.get(k))
        if meta:
            out.append(f"  {meta}")
        for b in (c.get("bullets") or "").split("\n")[:MAX_BULLETS]:
            if b.strip():
                out.append(f"  - {b.strip()[:BULLET_CHARS]}")
    return "\n".join(out)


def card_text(c: dict) -> str:
    return " ".join(str(c.get(k) or "") for k in ("title", "brand", "color", "bullets")).lower()


def _words(s: str) -> set[str]:
    return set(WORD_RE.findall(s.lower()))


@dataclass
class Check:
    ok: bool
    invalid_ids: list[str] = field(default_factory=list)
    unsupported: list[dict] = field(default_factory=list)  # {"attribute", "kind", "cited"}
    n_citations: int = 0
    n_attributes: int = 0
    abstained: bool = False


def check_answer(answer: str, cards: list[dict]) -> Check:
    shown = {c["product_id"]: c for c in cards}
    cited_all = CITE_RE.findall(answer)
    invalid = sorted({i for i in cited_all if i not in shown})
    brands = {c["brand"].lower() for c in cards if c.get("brand") and len(c["brand"]) > 1}
    unsupported, n_attr = [], 0
    # Sentence split that keeps "[ID]." with its sentence.
    for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z])|\n+", answer):
        cited = [i for i in CITE_RE.findall(sent) if i in shown]
        if not cited:
            continue
        texts = [card_text(shown[i]) for i in cited]
        words = _words(CITE_RE.sub(" ", sent))
        attrs = [(w, "colour") for w in words & COLOURS] + [
            (w, "material") for w in words & MATERIALS
        ]
        low = sent.lower()
        attrs += [(b, "brand") for b in brands if re.search(rf"(?<!\w){re.escape(b)}(?!\w)", low)]
        for a, kind in attrs:
            n_attr += 1
            if not any(re.search(rf"(?<!\w){re.escape(a)}(?!\w)", t) for t in texts):
                unsupported.append({"attribute": a, "kind": kind, "cited": cited})
    abstained = not cited_all and bool(ABSTAIN_RE.search(answer))
    ok = not invalid and not unsupported and (bool(cited_all) or abstained)
    return Check(ok, invalid, unsupported, len(cited_all), n_attr, abstained)


def merge_results(lists: list[list[dict]], n: int = N_CARDS) -> list[dict]:
    seen, out = set(), []
    for rank in range(max((len(x) for x in lists), default=0)):
        for lst in lists:
            if rank < len(lst) and lst[rank]["product_id"] not in seen:
                seen.add(lst[rank]["product_id"])
                out.append(lst[rank])
                if len(out) == n:
                    return out
    return out


NUM_CITE_RE = re.compile(r"\[(\d{1,2})\]")


def resolve_citations(answer: str, cards: list[dict]) -> tuple[str, list[str]]:
    """Replace [n] card numbers with [product_id]; return the text and out-of-range numbers."""
    bad = []

    def sub(m: re.Match) -> str:
        n = int(m.group(1))
        if 1 <= n <= len(cards):
            return f"[{cards[n - 1]['product_id']}]"
        bad.append(f"card {n}")
        return m.group(0)

    return NUM_CITE_RE.sub(sub, answer), bad


class Assistant:
    def __init__(self, llm, searcher: Searcher, k_per_query: int = 10):
        self.llm = llm
        self.searcher = searcher
        self.k = k_per_query

    def plan(self, request: str, trace: dict) -> list[str]:
        c = self.llm.complete_json(prompt("plan", request=request), PLAN_SCHEMA)
        trace["tokens"]["in"] += c.input_tokens
        trace["tokens"]["out"] += c.output_tokens
        trace["timings_ms"]["plan"] = c.seconds * 1000
        trace["plan_raw"] = c.text
        try:
            plan = Plan.model_validate(json.loads(c.text))
            raw = [q.strip() for q in plan.queries if q.strip()][:3]
            # Code check (as for the evaluation rewrites): drop planned queries that add a
            # number, colour, material or size word the request does not contain.
            from shopsearch.assistant.evaluate import faithful

            queries = [q for q in raw if faithful(request, q)[0]] or [request]
            trace["plan_dropped"] = [q for q in raw if q not in queries]
            trace["plan_valid"] = True
        except (json.JSONDecodeError, ValidationError):
            queries = [request]
            trace["plan_valid"] = False
        return queries

    def answer(
        self, request: str, cards: list[dict], trace: dict, feedback: str | None = None
    ) -> str:
        p = prompt("answer", request=request, cards=format_cards(cards))
        if feedback:
            p += f"\n\nYour previous answer had problems: {feedback}\nWrite a corrected answer that follows every rule."
        c = self.llm.complete(p)
        trace["tokens"]["in"] += c.input_tokens
        trace["tokens"]["out"] += c.output_tokens
        trace["timings_ms"]["answer"] = trace["timings_ms"].get("answer", 0.0) + c.seconds * 1000
        text, bad = resolve_citations(c.text, cards)
        trace.setdefault("bad_card_numbers", []).append(bad)
        return text

    def run(self, request: str) -> dict:
        t0 = time.perf_counter()
        trace = {
            "request": request,
            "prompt_version": PROMPT_VERSION,
            "llm": getattr(self.llm, "name", "?"),
            "tokens": {"in": 0, "out": 0},
            "timings_ms": {},
        }
        queries = self.plan(request, trace)
        trace["queries"] = queries
        t = time.perf_counter()
        lists = [self.searcher.search(q, self.k) for q in queries]
        cards = [
            dict(self.searcher.card(c["product_id"]), score=c.get("score"))
            for c in merge_results(lists)
        ]
        trace["timings_ms"]["search"] = (time.perf_counter() - t) * 1000
        trace["shown_ids"] = [c["product_id"] for c in cards]
        attempts = []
        feedback = None
        final, status = None, None
        t = time.perf_counter()
        for attempt in range(2):
            ans = self.answer(request, cards, trace, feedback)
            chk = check_answer(ans, cards)
            bad = trace["bad_card_numbers"][-1]
            if bad:  # an out-of-range card number is an invalid citation
                chk.invalid_ids += bad
                chk.n_citations += len(bad)
                chk.ok = False
            attempts.append({"answer": ans, "check": chk.__dict__})
            if chk.ok:
                final, status = ans, "ok" if attempt == 0 else "regenerated"
                break
            problems = []
            if chk.invalid_ids:
                problems.append(
                    f"these citations are not product cards: {', '.join(chk.invalid_ids)}"
                )
            for u in chk.unsupported:
                problems.append(f"'{u['attribute']}' is not in the card of {', '.join(u['cited'])}")
            if not chk.n_citations and not chk.abstained:
                problems.append(
                    "write the card number in square brackets after each product you recommend, like [2]"
                )
            feedback = "; ".join(problems)
        trace["timings_ms"]["check"] = (time.perf_counter() - t) * 1000 - trace["timings_ms"].get(
            "answer", 0.0
        )
        if final is None:
            status = "fallback"
            final = (
                "Here are the top results:\n"
                + "\n".join(f"- {c['title']} [{c['product_id']}]" for c in cards[:3])
                if cards
                else "I couldn't find any products for that request."
            )
        trace["attempts"] = attempts
        trace["status"] = status
        trace["answer"] = final
        trace["cited_ids"] = CITE_RE.findall(final)
        trace["abstained"] = check_answer(final, cards).abstained
        trace["timings_ms"]["total"] = (time.perf_counter() - t0) * 1000
        return trace
