"""Step 6: evaluate the assistant with the human ESCI labels.

    python -m shopsearch.assistant.evaluate build --n 200     # conversational rewrites of test queries
    python -m shopsearch.assistant.evaluate run               # assistant on every request -> traces + metrics

``build`` draws N test queries (seed 0) and asks the LLM to rewrite each as a shopper's request
(prompt rewrite_v1). Requests are written to results/step6_requests_<locale>.jsonl so the set is
fixed and reviewable. ``run`` sends each request through the full assistant and grades it:

* citation validity: cited ids that are in the shown cards (first attempt, and final answer);
* recommendation precision: share of cited products labelled E for the original query
  (unjudged cited products are counted separately, not as wrong);
* unsupported attribute rate: stated colours / materials / brands not found in the cited
  product's card (first attempt, and final answer);
* abstention: when none of the shown cards is labelled E for the query, did it say so? And how
  often did it abstain although an E product was shown?
* outcome mix (ok / regenerated / fallback), latency per stage and tokens per answer.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time

import numpy as np
import polars as pl

from shopsearch.assistant.core import (
    COLOURS,
    MATERIALS,
    WORD_RE,
    Assistant,
    PipelineSearcher,
    prompt,
)
from shopsearch.assistant.llm import make_llm
from shopsearch.data import load_split, to_markdown
from shopsearch.paths import results_dir
from shopsearch.retrieval.common import runs_dir

REWRITE_VERSION = (
    "v2"  # v1 added constraints in 16 of 30 spot-checked rewrites (docs/PROGRESS.md D25)
)
SIZE_WORDS = {"small", "medium", "large", "xl", "xxl", "size", "inch", "inches", "ft", "feet", "oz", "ounce", "ounces",
              "pack", "pair", "pairs", "set", "count", "lb", "pound", "cm", "mm", "liter", "gallon", "cheap", "affordable",
              "price", "budget", "$"}  # fmt: skip
NUM_RE = re.compile(r"\d+(?:[./]\d+)?")


def faithful(query: str, rewrite: str) -> tuple[bool, list[str]]:
    """A rewrite may not introduce numbers, colours, materials or size/price words that are not
    in the query (checked in code; the LLM is not trusted to follow the instruction)."""
    from shopsearch.retrieval.bm25 import STEMMER

    def stems(text: str) -> set[str]:
        return set(STEMMER.stemWords(WORD_RE.findall(text.lower())))

    watched = stems(" ".join(COLOURS | MATERIALS | SIZE_WORDS))
    added = sorted((stems(rewrite) - stems(query)) & watched)
    added += sorted(set(NUM_RE.findall(rewrite)) - set(NUM_RE.findall(query)))
    return not added, added


def requests_path(locale: str = "us"):
    return results_dir() / f"step6_requests_{locale}.jsonl"


def build(n: int, locale: str = "us", llm=None) -> None:
    queries, _ = load_split("test", locale, allow_test=True)
    sample = queries.sample(n=n, seed=0)
    llm = llm or make_llm()
    rows = []
    for qid, q in zip(sample["query_id"].to_list(), sample["query"].to_list(), strict=True):
        c = llm.complete(prompt("rewrite", version=REWRITE_VERSION, query=q), max_tokens=80)
        text = c.text.strip().strip('"').split("\n")[0].removeprefix("Request:").strip()
        ok, added = faithful(q, text)
        rows.append({"query_id": qid, "query": q, "request": text if ok and text else f"I'm looking for {q}.",
                     "llm_rewrite": text, "rewrite_kept": bool(ok and text), "added_terms": added})  # fmt: skip
    kept = sum(r["rewrite_kept"] for r in rows)
    print(f"rewrites kept {kept}/{len(rows)}; the rest use the template 'I'm looking for <query>.'")
    with open(requests_path(locale), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} requests -> {requests_path(locale)}")


def grade(trace: dict, labels: dict[str, str]) -> dict:
    first = trace["attempts"][0]["check"]
    cited = trace["cited_ids"]
    shown_e = [p for p in trace["shown_ids"] if labels.get(p) == "E"]
    cited_lab = [labels.get(p) for p in cited]
    final_chk = trace["attempts"][-1]["check"] if trace["status"] != "fallback" else None
    return {
        "status": trace["status"],
        "plan_valid": trace["plan_valid"],
        "n_queries": len(trace["queries"]),
        "first_n_cited": first["n_citations"],
        "first_invalid": len(first["invalid_ids"]),
        "first_attrs": first["n_attributes"],
        "first_unsupported": len(first["unsupported"]),
        "final_attrs": final_chk["n_attributes"] if final_chk else 0,
        "final_unsupported": len(final_chk["unsupported"]) if final_chk else 0,
        "final_n_cited": len(cited),
        "final_invalid": sum(p not in trace["shown_ids"] for p in cited),
        "cited_E": sum(lab == "E" for lab in cited_lab),
        "cited_judged": sum(lab is not None for lab in cited_lab),
        "e_shown": len(shown_e) > 0,
        "abstained": trace["abstained"],
        **{f"ms_{k}": v for k, v in trace["timings_ms"].items()},
        "tokens_in": trace["tokens"]["in"],
        "tokens_out": trace["tokens"]["out"],
    }


def run(locale: str = "us", limit: int | None = None) -> None:
    from shopsearch.serve.pipeline import Config, Pipeline

    reqs = [json.loads(line) for line in open(requests_path(locale), encoding="utf-8")]
    if limit:
        reqs = reqs[:limit]
    _, qrels = load_split("test", locale, allow_test=True)
    by_q: dict[int, dict[str, str]] = {}
    for q, p, lab in qrels.select("query_id", "product_id", "esci_label").iter_rows():
        by_q.setdefault(q, {})[p] = lab
    pipe = Pipeline.load(Config())
    assistant = Assistant(make_llm(), PipelineSearcher(pipe))
    out_path = runs_dir(locale) / "assistant_traces_test.jsonl"
    grades = []
    t0 = time.perf_counter()
    with open(out_path, "w", encoding="utf-8") as f:
        for i, r in enumerate(reqs):
            tr = assistant.run(r["request"])
            tr.update({"query_id": r["query_id"], "esci_query": r["query"]})
            g = grade(tr, by_q.get(r["query_id"], {}))
            tr["grade"] = g
            f.write(json.dumps(tr, ensure_ascii=False) + "\n")
            grades.append(g)
            if i % 10 == 0:
                print(f"{i + 1}/{len(reqs)} {time.perf_counter() - t0:.0f} s", flush=True)
    write_metrics(pl.DataFrame(grades), locale)


def write_metrics(g: pl.DataFrame, locale: str = "us") -> None:
    def ratio(a, b):
        return f"{a / b:.1%} ({a}/{b})" if b else "-"

    n = g.height
    no_e = g.filter(~pl.col("e_shown"))
    has_e = g.filter(pl.col("e_shown"))
    rows = [
        ("requests", str(n)),
        ("plan JSON valid", ratio(int(g["plan_valid"].sum()), n)),
        (
            "citation validity, first attempt",
            ratio(
                int(g["first_n_cited"].sum() - g["first_invalid"].sum()),
                int(g["first_n_cited"].sum()),
            ),
        ),
        (
            "citation validity, final answer",
            ratio(
                int(g["final_n_cited"].sum() - g["final_invalid"].sum()),
                int(g["final_n_cited"].sum()),
            ),
        ),
        (
            "recommendation precision (cited products labelled E)",
            ratio(int(g["cited_E"].sum()), int(g["final_n_cited"].sum())),
        ),
        (
            "  cited products that are judged at all",
            ratio(int(g["cited_judged"].sum()), int(g["final_n_cited"].sum())),
        ),
        (
            "  E among judged cited products",
            ratio(int(g["cited_E"].sum()), int(g["cited_judged"].sum())),
        ),
        (
            "unsupported attribute rate, first attempt",
            ratio(int(g["first_unsupported"].sum()), int(g["first_attrs"].sum())),
        ),
        (
            "unsupported attribute rate, final answer (checker)",
            ratio(int(g["final_unsupported"].sum()), int(g["final_attrs"].sum())),
        ),
        (
            "correct abstention (no E product shown -> said so)",
            ratio(int(no_e["abstained"].sum()), no_e.height),
        ),
        (
            "abstained although an E product was shown",
            ratio(int(has_e["abstained"].sum()), has_e.height),
        ),
        ("outcome: ok first time", ratio(int((g["status"] == "ok").sum()), n)),
        ("outcome: fixed by one regeneration", ratio(int((g["status"] == "regenerated").sum()), n)),
        ("outcome: fell back to a plain list", ratio(int((g["status"] == "fallback").sum()), n)),
    ]
    for k in ("plan", "search", "answer", "total"):
        col = f"ms_{k}"
        if col in g.columns:
            v = g[col].drop_nulls().to_numpy()
            rows.append(
                (
                    f"latency {k} p50 / p95 (ms)",
                    f"{np.percentile(v, 50):.0f} / {np.percentile(v, 95):.0f}",
                )
            )
    rows.append(
        (
            "tokens per request in / out (mean)",
            f"{g['tokens_in'].mean():.0f} / {g['tokens_out'].mean():.0f}",
        )
    )
    df = pl.DataFrame({"metric": [r[0] for r in rows], "value": [r[1] for r in rows]})
    md = to_markdown(df)
    (results_dir() / f"step6_assistant_{locale}.md").write_text(md + "\n", encoding="utf-8")
    g.write_parquet(runs_dir(locale) / "assistant_grades_test.parquet")
    print(md)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Assistant evaluation (Step 6)")
    p.add_argument("cmd", choices=["build", "run", "metrics"])
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args(argv)
    if args.cmd == "build":
        build(args.n)
    elif args.cmd == "run":
        run(limit=args.limit)
    else:
        write_metrics(pl.read_parquet(runs_dir() / "assistant_grades_test.parquet"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
