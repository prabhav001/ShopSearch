"""Step 4: load test the running service with a fixed query log at increasing request rates.

    uvicorn shopsearch.serve.app:app --port 8000 &
    python -m shopsearch.serve.loadtest --url http://127.0.0.1:8000 --rps 2 5 10 20 40 --seconds 30

Query log: 1,000 val queries drawn once with seed 0 (fixed, so runs are comparable). Requests
are sent open-loop at a constant rate (a new request every 1/rps seconds, whether or not earlier
ones finished), which is how real traffic arrives and what exposes queueing. Per level: achieved
throughput, client-side p50/p95/p99, server-side p50/p95 per stage, errors. The service is
"saturated" at the first level where throughput falls below 95% of the target or client p95
exceeds 4x its value at the lowest level.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time

import httpx
import numpy as np
import polars as pl

from shopsearch.data import load_split, to_markdown
from shopsearch.serve.pipeline import STAGES


def query_log(n: int = 1000, seed: int = 0) -> list[str]:
    q, _ = load_split("val")
    return q.sample(n=min(n, q.height), seed=seed)["query"].to_list()


async def one_level(
    client: httpx.AsyncClient, url: str, queries: list[str], rps: float, seconds: float, offset: int
):
    n = int(rps * seconds)
    lat, stages, errors = [], {s: [] for s in (*STAGES, "total")}, 0
    t_start = time.perf_counter()

    async def fire(i: int):
        nonlocal errors
        q = queries[(offset + i) % len(queries)]
        t0 = time.perf_counter()
        try:
            r = await client.get(
                f"{url}/search", params={"q": q, "k": 10, "debug": "true"}, timeout=60
            )
            r.raise_for_status()
            lat.append((time.perf_counter() - t0) * 1000)
            for s, v in r.json()["timings_ms"].items():
                stages[s].append(v)
        except Exception:  # noqa: BLE001 - every failure is counted
            errors += 1

    tasks = []
    for i in range(n):
        target = t_start + i / rps
        delay = target - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        tasks.append(asyncio.create_task(fire(i)))
    await asyncio.gather(*tasks)
    wall = time.perf_counter() - t_start
    row = {
        "target rps": rps,
        "achieved rps": round(len(lat) / wall, 2),
        "requests": n,
        "errors": errors,
        "client p50 ms": round(float(np.percentile(lat, 50)), 1) if lat else None,
        "client p95 ms": round(float(np.percentile(lat, 95)), 1) if lat else None,
        "client p99 ms": round(float(np.percentile(lat, 99)), 1) if lat else None,
    }
    for s, v in stages.items():
        if v:
            row[f"{s} p50"] = round(float(np.percentile(v, 50)), 2)
            row[f"{s} p95"] = round(float(np.percentile(v, 95)), 2)
    return row


async def run(url: str, levels: list[float], seconds: float) -> pl.DataFrame:
    queries = query_log()
    rows = []
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=200)) as client:
        health = (await client.get(f"{url}/health", timeout=60)).json()
        print(json.dumps(health))
        for i, rps in enumerate(levels):
            row = await one_level(client, url, queries, rps, seconds, offset=i * 997)
            print(row, flush=True)
            rows.append(row)
    return pl.DataFrame(rows)


def saturation(df: pl.DataFrame) -> float | None:
    base_p95 = df["client p95 ms"][0]
    for r in df.iter_rows(named=True):
        if r["achieved rps"] < 0.95 * r["target rps"] or (r["client p95 ms"] or 0) > 4 * base_p95:
            return r["target rps"]
    return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Load test (Step 4)")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--rps", type=float, nargs="+", default=[2, 5, 10, 20, 40])
    p.add_argument("--seconds", type=float, default=30)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    df = asyncio.run(run(args.url, args.rps, args.seconds))
    sat = saturation(df)
    md = to_markdown(df) + f"\n\nSaturates at: {sat if sat else 'not reached'} rps\n"
    print(md)
    if args.out:
        open(args.out, "w", encoding="utf-8").write(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
