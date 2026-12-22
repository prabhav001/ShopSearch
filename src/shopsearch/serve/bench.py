"""Step 4: per-stage latency of every ranker configuration, one query at a time (no queueing).

    python -m shopsearch.serve.bench --rankers retrieval lgbm student stack --n 500

Uses the fixed query log of the load test (val queries, seed 0) and the real pipeline. Writes
results/step4_latency_<locale>.md and .json (system name -> p95 ms, read by the final report).
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import polars as pl

from shopsearch.data import to_markdown
from shopsearch.paths import results_dir
from shopsearch.serve.loadtest import query_log
from shopsearch.serve.pipeline import STAGES, Config, Pipeline

SYSTEM_NAME = {
    "retrieval": "Hybrid, no re-ranking",
    "lgbm": "Hybrid + LambdaMART",
    "student": "Hybrid + distilled student (all 100)",
    "stack": "Hybrid + LambdaMART with student score",
    "cascade": "Hybrid + LambdaMART, student on its top 20 (served)",
}


def bench(p: Pipeline, ranker: str, queries: list[str]) -> dict:
    for q in queries[:10]:
        p.search(q, ranker=ranker)  # warm-up
    t = [p.search(q, ranker=ranker).timings_ms for q in queries]
    row = {"ranker": ranker, "queries": len(queries)}
    for s in (*STAGES, "total"):
        v = [x[s] for x in t]
        row[f"{s} p50"] = round(float(np.percentile(v, 50)), 2)
        row[f"{s} p95"] = round(float(np.percentile(v, 95)), 2)
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Per-stage latency benchmark (Step 4)")
    ap.add_argument("--rankers", nargs="+", default=["retrieval", "lgbm", "student", "stack"])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--tag", default="", help="suffix for the variant (e.g. int8_len64)")
    args = ap.parse_args(argv)
    cfg = Config()
    p = Pipeline.load(cfg)
    queries = query_log()[: args.n]
    rows = []
    for r in args.rankers:
        if r in ("student", "stack") and p.student is None:
            continue
        rows.append(bench(p, r, queries))
        print(rows[-1], flush=True)
    df = pl.DataFrame(rows).with_columns(
        pl.lit(cfg.device).alias("device"),
        pl.lit(cfg.student_device).alias("student device"),
        pl.lit(f"len {cfg.student_max_len}{' int8' if cfg.student_int8 else ''}").alias("student"),
    )
    tag = f"_{args.tag}" if args.tag else ""
    loc = cfg.locale
    (results_dir() / f"step4_latency_{loc}{tag}.md").write_text(
        to_markdown(df) + "\n", encoding="utf-8"
    )
    lat = {SYSTEM_NAME[r["ranker"]]: r["total p95"] for r in rows}
    (results_dir() / f"step4_latency_{loc}{tag}.json").write_text(json.dumps(lat, indent=1))
    print(to_markdown(df))
    return 0


if __name__ == "__main__":
    sys.exit(main())
