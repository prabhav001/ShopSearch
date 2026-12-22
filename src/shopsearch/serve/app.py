"""Step 4: the FastAPI service.

    uvicorn shopsearch.serve.app:app --port 8000          (env: SHOPSEARCH_RANKER, _DEVICE, ...)

GET /search?q=...&k=10[&debug=true][&ranker=lgbm]  ranked products (+ per-stage timings in debug)
GET /health                                          models and index loaded
GET /metrics                                         request count, per-stage latency histograms,
                                                     empty-result rate (JSON)

Everything is loaded once at start-up (lifespan), never per request. Requests are handled one at a
time per worker (the pipeline is CPU-bound and uses intra-op threads), so the endpoint is a plain
``def``: FastAPI runs it in its thread pool and a lock keeps one search per process at a time.
"""

from __future__ import annotations

import threading
import time
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException, Query

from shopsearch.serve.pipeline import STAGES, Config, Pipeline

BUCKETS_MS = (1, 2, 5, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 500, 1000, float("inf"))


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.count = 0
        self.empty = 0
        self.errors = 0
        self.hist = {s: [0] * len(BUCKETS_MS) for s in (*STAGES, "total")}
        self.recent: dict[str, list[float]] = {s: [] for s in (*STAGES, "total")}

    def observe(self, timings: dict[str, float], empty: bool) -> None:
        with self.lock:
            self.count += 1
            self.empty += int(empty)
            for s, v in timings.items():
                if s not in self.hist:
                    continue
                self.hist[s][next(i for i, b in enumerate(BUCKETS_MS) if v <= b)] += 1
                self.recent[s].append(v)
                if len(self.recent[s]) > 10_000:
                    del self.recent[s][:5_000]

    def snapshot(self) -> dict:
        with self.lock:
            pct = {
                s: {"p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95))}
                if v
                else None
                for s, v in self.recent.items()
            }
            return {
                "requests": self.count,
                "errors": self.errors,
                "empty_result_rate": self.empty / self.count if self.count else 0.0,
                "latency_ms_recent": pct,
                "histogram_ms": {
                    s: {
                        ("le_inf" if b == float("inf") else f"le_{b:g}"): c
                        for b, c in zip(BUCKETS_MS, h, strict=True)
                    }
                    for s, h in self.hist.items()
                },
            }


state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.perf_counter()
    state["pipeline"] = Pipeline.load(Config())
    state["metrics"] = Metrics()
    state["lock"] = threading.Lock()
    state["load_seconds"] = time.perf_counter() - t0
    state["pipeline"].search("warm up query", k=10)  # first call pays one-off allocation costs
    yield
    state.clear()


app = FastAPI(title="ShopSearch", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    p: Pipeline | None = state.get("pipeline")
    if p is None:
        raise HTTPException(503, "loading")
    return {
        "status": "ok",
        "ranker": p.cfg.ranker,
        "device": p.cfg.device,
        "student_device": p.cfg.student_device,
        "dense": p.cfg.dense,
        "index": p.cfg.index,
        "index_size": int(p.index.ntotal),
        "load_seconds": round(state["load_seconds"], 1),
    }


@app.get("/search")
def search(
    q: str = Query(..., min_length=1, max_length=300),
    k: int = Query(10, ge=1, le=100),
    debug: bool = False,
    ranker: str | None = Query(None, pattern="^(lgbm|student|stack|cascade|retrieval)$"),
) -> dict:
    p: Pipeline = state["pipeline"]
    m: Metrics = state["metrics"]
    try:
        with state["lock"]:
            res = p.search(q, k=k, ranker=ranker)
    except Exception as e:  # noqa: BLE001 - counted, then re-raised as HTTP 500
        with m.lock:
            m.errors += 1
        raise HTTPException(500, str(e)) from e
    m.observe(res.timings_ms, empty=not res.products)
    out = {"query": q, "results": res.products}
    if debug:
        out["timings_ms"] = {s: round(v, 2) for s, v in res.timings_ms.items()}
        out["n_candidates"] = res.n_candidates
    return out


@app.get("/metrics")
def metrics() -> dict:
    return state["metrics"].snapshot()
