"""Step 2c: exact vs approximate FAISS indexes for the bi-encoder (CPU, one query at a time).

    python -m shopsearch.retrieval.index --name dense_ft

Uses the corpus embeddings in ``indexes/<locale>/<name>/emb.npy``. For each index: build time,
size in memory, Recall@100 on E (the task metric), overlap of its top 100 with exact search,
and p50 / p95 latency of a single query (batch size 1, as the service sends them), excluding
query encoding. The chosen index is saved as ``<name>/<index>.faiss`` for the service.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import faiss
import numpy as np
import polars as pl

from shopsearch.data import load_split, to_markdown
from shopsearch.metrics import recall_per_query
from shopsearch.retrieval.common import indexes_dir, topk_to_run
from shopsearch.retrieval.dense import encode_queries, load_encoder
from shopsearch.stats import bootstrap_ci

K = 100


def build(kind: str, emb: np.ndarray) -> faiss.Index:
    d = emb.shape[1]
    if kind == "flat":
        index = faiss.IndexFlatIP(d)
    elif kind == "hnsw32":
        index = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 200
    elif kind == "ivfpq":
        quant = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFPQ(quant, d, 4096, 48, 8, faiss.METRIC_INNER_PRODUCT)
        index.train(emb)
    elif kind == "ivfflat":
        quant = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFFlat(quant, d, 4096, faiss.METRIC_INNER_PRODUCT)
        index.train(emb)
    else:
        raise ValueError(kind)
    index.add(emb)
    return index


def set_search_param(index: faiss.Index, kind: str, value: int | None) -> None:
    if value is None:
        return
    if kind == "hnsw32":
        index.hnsw.efSearch = value
    elif kind in ("ivfpq", "ivfflat"):
        index.nprobe = value


SETTINGS = {
    "flat": [None],
    "hnsw32": [128, 256, 512],
    "ivfflat": [16, 64],
    "ivfpq": [16, 64],
}
PARAM_NAME = {"flat": "-", "hnsw32": "efSearch", "ivfflat": "nprobe", "ivfpq": "nprobe"}


def latency_ms(index: faiss.Index, q: np.ndarray, n: int = 500) -> tuple[float, float]:
    times = []
    for i in range(min(n, len(q))):
        t0 = time.perf_counter()
        index.search(q[i : i + 1], K)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.percentile(times, 50)), float(np.percentile(times, 95))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="FAISS index comparison (Step 2c)")
    p.add_argument("--name", required=True, help="dense run name whose embeddings to index")
    p.add_argument("--locale", default="us")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--save", default="hnsw32", help="index kind to save for serving")
    p.add_argument("--save-param", type=int, default=256)
    args = p.parse_args(argv)
    faiss.omp_set_num_threads(args.threads)

    d = indexes_dir(args.locale) / args.name
    emb = np.load(d / "emb.npy")
    pids = np.load(d / "product_ids.npy", allow_pickle=True)
    meta = json.loads((d / "meta.json").read_text())
    queries, qrels = load_split("val", args.locale)
    enc = load_encoder(meta["model"], device="cpu")  # CPU: never compete with GPU jobs
    q = encode_queries(enc, queries["query"].to_list(), meta["prompt"])
    qids = queries["query_id"].to_numpy()

    exact_idx = None
    rows = []
    for kind, params in SETTINGS.items():
        t0 = time.perf_counter()
        index = build(kind, emb)
        build_s = time.perf_counter() - t0
        size_mb = faiss.serialize_index(index).nbytes / 2**20
        for param in params:
            set_search_param(index, kind, param)
            sc, idx = index.search(q, K)  # FAISS returns (distances, ids)
            if kind == "flat":
                exact_idx = idx
            overlap = np.mean(
                [len(set(a) & set(b)) / K for a, b in zip(idx, exact_idx, strict=True)]
            )
            run = topk_to_run(qids, idx, sc, pids)
            rec = recall_per_query(run, qrels, k=K)["recall"].fill_null(np.nan).to_numpy()
            p50, p95 = latency_ms(index, q)
            rows.append(
                {
                    "index": kind,
                    "param": f"{PARAM_NAME[kind]}={param}" if param else "-",
                    "R@100 E [95% CI]": bootstrap_ci(rec).fmt(),
                    "overlap@100 with exact": round(float(overlap), 4),
                    "p50 ms": round(p50, 2),
                    "p95 ms": round(p95, 2),
                    "size MB": round(size_mb),
                    "build s": round(build_s),
                }
            )
            print(rows[-1])
        if kind == args.save:
            set_search_param(index, kind, args.save_param)
            faiss.write_index(index, str(d / f"{kind}.faiss"))
    table = pl.DataFrame(rows)
    md = to_markdown(table)
    (d / "index_comparison.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
