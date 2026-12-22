"""The whole search pipeline for one query, timed per stage.

    encode query -> BM25 top-200 + ANN top-200 -> RRF top-100 -> features -> ranker -> top k

Everything is loaded once in ``Pipeline.load``; ``search`` does no disk I/O. The same object is
used by the FastAPI service, the load test, the assistant and offline checks, so they all run
identical code.

Rankers: ``lgbm`` (LambdaMART on the hand-built features), ``student`` (distilled cross-encoder,
expected gain of its kd head, on all 100 candidates), ``cascade`` (LambdaMART on 100, then the
student re-orders LambdaMART's top ``cascade_k``; the default, see docs/PROGRESS.md D23) and
``stack`` (LambdaMART with the student score as a feature).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import faiss
import lightgbm as lgb
import numpy as np
import polars as pl
import torch

from shopsearch.ranking.candidates import DEPTH, N_CANDIDATES, fuse_lists
from shopsearch.ranking.features import FEATURES, FeatureBuilder
from shopsearch.retrieval.bm25 import BM25Retriever
from shopsearch.retrieval.common import indexes_dir, load_corpus, models_dir
from shopsearch.retrieval.dense import load_encoder

STAGES = ("encode", "bm25", "ann", "fusion", "features", "rank")


@dataclass
class Config:
    locale: str = "us"
    dense: str = os.environ.get("SHOPSEARCH_DENSE", "dense_ft_judged_i_s0")
    index: str = os.environ.get("SHOPSEARCH_INDEX", "hnsw32.faiss")  # efSearch set below (D15)
    ef_search: int = int(os.environ.get("SHOPSEARCH_EF", "256"))
    ranker: str = os.environ.get("SHOPSEARCH_RANKER", "cascade")
    cascade_k: int = int(os.environ.get("SHOPSEARCH_CASCADE_K", "20"))
    lgbm: str = os.environ.get("SHOPSEARCH_LGBM", "lgbm_judged_cf/seed0.txt")
    stack: str = os.environ.get("SHOPSEARCH_STACK", "lgbm_stack_cf/seed0.txt")
    student: str = os.environ.get("SHOPSEARCH_STUDENT", "student_s0")
    student_max_len: int = int(os.environ.get("SHOPSEARCH_STUDENT_LEN", "128"))
    student_int8: bool = os.environ.get("SHOPSEARCH_STUDENT_INT8", "0") == "1"
    device: str = os.environ.get("SHOPSEARCH_DEVICE", "cpu")
    # The student alone may run on the GPU while retrieval and features stay on the CPU (D24).
    student_device: str = os.environ.get(
        "SHOPSEARCH_STUDENT_DEVICE", os.environ.get("SHOPSEARCH_DEVICE", "cpu")
    )
    threads: int = int(os.environ.get("SHOPSEARCH_THREADS", "8"))


@dataclass
class Result:
    products: list[dict]
    timings_ms: dict[str, float] = field(default_factory=dict)
    n_candidates: int = 0


class Pipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    @classmethod
    def load(cls, cfg: Config | None = None) -> Pipeline:
        cfg = cfg or Config()
        self = cls(cfg)
        torch.set_num_threads(cfg.threads)
        faiss.omp_set_num_threads(cfg.threads)
        d = indexes_dir(cfg.locale) / cfg.dense
        meta = json.loads((d / "meta.json").read_text())
        self.prompt = meta["prompt"]
        self.encoder = load_encoder(meta["model"], device=cfg.device)
        if cfg.device == "cpu":
            self.encoder.float()
        self.index = faiss.read_index(str(d / cfg.index))
        if hasattr(self.index, "hnsw"):
            self.index.hnsw.efSearch = cfg.ef_search
        self.bm25 = BM25Retriever.load(locale=cfg.locale)
        self.product_ids = self.bm25.product_ids
        self.features = FeatureBuilder.load(cfg.dense, cfg.locale)
        cards = load_corpus(
            cfg.locale, ["product_id", "title", "brand", "color", "bullets", "text"]
        )
        self.cards = cards
        # Every ranker whose files exist is loaded, so one process can serve (and benchmark) all.
        self.boosters = {}
        for name, path in (("lgbm", cfg.lgbm), ("stack", cfg.stack)):
            if (models_dir() / path).exists():
                self.boosters[name] = lgb.Booster(model_file=str(models_dir() / path))
        self.student = None
        if (models_dir() / cfg.student / "model.pt").exists():
            from shopsearch.ranking.crossenc import PairModel, load_tokenizer

            self.student, smeta = PairModel.load(
                models_dir() / cfg.student, device=cfg.student_device
            )
            if cfg.student_int8 and cfg.student_device == "cpu":
                self.student = torch.ao.quantization.quantize_dynamic(
                    self.student, {torch.nn.Linear}, dtype=torch.qint8
                )
            self.student_tok = load_tokenizer(smeta["base"])
            self.texts = cards["text"].to_list()
        if cfg.ranker in ("lgbm", "stack") and cfg.ranker not in self.boosters:
            raise FileNotFoundError(f"ranker {cfg.ranker} not found")
        if cfg.ranker in ("student", "stack", "cascade") and self.student is None:
            raise FileNotFoundError("student model not found")
        self.n_requests = 0
        return self

    def _student_scores(self, query: str, rows: np.ndarray) -> np.ndarray:
        from shopsearch.ranking.crossenc import expected_gain, tokenize

        enc = tokenize(
            self.student_tok,
            [query] * len(rows),
            [self.texts[r] or "" for r in rows],
            self.cfg.student_max_len,
            self.cfg.student_device,
        )
        with torch.inference_mode():
            if self.cfg.student_device == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = self.student(**enc)
            else:
                out = self.student(**enc)
        return expected_gain(out["kd"]).float().cpu().numpy()

    def search(self, query: str, k: int = 10, ranker: str | None = None) -> Result:
        ranker = ranker or self.cfg.ranker
        t = {}
        t0 = time.perf_counter()
        with torch.inference_mode():
            q = self.encoder.encode(
                [query], prompt=self.prompt, normalize_embeddings=True, convert_to_numpy=True
            ).astype(np.float32)
        t["encode"] = time.perf_counter()
        b_idx, _ = self.bm25.search([query], k=DEPTH)
        t["bm25"] = time.perf_counter()
        _, a_idx = self.index.search(q, DEPTH)
        t["ann"] = time.perf_counter()
        b_rows, a_rows = b_idx[0][b_idx[0] >= 0], a_idx[0][a_idx[0] >= 0]
        schema = {"query_id": pl.Int64, "product_id": pl.String, "rank": pl.Int32}
        # Explicit schema: a query with no BM25 match must still give a typed (empty) list.
        bm = pl.DataFrame(
            {
                "query_id": np.zeros(len(b_rows), dtype=np.int64),
                "product_id": self.product_ids[b_rows].tolist(),
                "rank": np.arange(1, len(b_rows) + 1, dtype=np.int32),
            },
            schema=schema,
        )
        de = pl.DataFrame(
            {
                "query_id": np.zeros(len(a_rows), dtype=np.int64),
                "product_id": self.product_ids[a_rows].tolist(),
                "rank": np.arange(1, len(a_rows) + 1, dtype=np.int32),
            },
            schema=schema,
        )
        cands = fuse_lists(bm, de, n=N_CANDIDATES)
        t["fusion"] = time.perf_counter()
        pids = cands["product_id"].to_list()
        if not pids:
            self.n_requests += 1
            return Result([], {s: 0.0 for s in STAGES}, 0)
        ranks = cands.select("rank_bm25", "rank_dense", "rank_rrf").to_numpy()
        rows = np.fromiter(
            (self.features.pid_to_row[p] for p in pids), dtype=np.int64, count=len(pids)
        )
        x = None
        if ranker in ("lgbm", "stack", "cascade"):
            x = self.features.for_query(query, q[0], pids, ranks)
        t["features"] = time.perf_counter()
        if ranker == "lgbm":
            scores = self.boosters["lgbm"].predict(x)
        elif ranker == "student":
            scores = self._student_scores(query, rows)
        elif ranker == "cascade":
            lg = self.boosters["lgbm"].predict(x)
            top = np.argsort(-lg, kind="stable")[: self.cfg.cascade_k]
            # Below the top k: LambdaMART order, shifted under every re-ranked product.
            scores = lg - lg.max() - 2.0
            scores[top] = self._student_scores(query, rows[top])  # expected gain, in [0, 1]
        elif ranker == "stack":
            s = self._student_scores(query, rows)
            scores = self.boosters["stack"].predict(np.column_stack([x, s]))
        elif ranker == "retrieval":
            scores = -ranks[:, 2].astype(float)
        else:
            raise ValueError(ranker)
        t["rank"] = time.perf_counter()
        order = np.argsort(-scores, kind="stable")[:k]
        out = []
        for i in order:
            r = rows[i]
            out.append(
                {
                    "product_id": pids[i],
                    "score": float(scores[i]),
                    "title": self.cards["title"][int(r)],
                    "brand": self.cards["brand"][int(r)],
                    "color": self.cards["color"][int(r)],
                }
            )
        prev, timings = t0, {}
        for s in STAGES:
            timings[s] = (t[s] - prev) * 1000
            prev = t[s]
        timings["total"] = (t["rank"] - t0) * 1000
        self.n_requests += 1
        return Result(out, timings, len(pids))

    def card(self, product_id: str) -> dict:
        r = self.features.pid_to_row[product_id]
        row = self.cards.row(r, named=True)
        return {k: row[k] for k in ("product_id", "title", "brand", "color", "bullets")}


assert set(FEATURES)  # features module must import cleanly at start-up
