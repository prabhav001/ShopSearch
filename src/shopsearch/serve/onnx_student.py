"""Version 2, item 9: the student on CPU through ONNX Runtime (fp32 and dynamic INT8).

    python -m shopsearch.serve.onnx_student export --student student_s0
    python -m shopsearch.serve.onnx_student bench --student student_s0

PyTorch's dynamic INT8 gave no speed-up on this CPU (D22). ONNX Runtime fuses the transformer
graph and has its own INT8 kernels, the usual route to a fast CPU cross-encoder. ``bench``
reports latency for the cascade's 10 and 20 candidates and how closely the ONNX scores match
PyTorch's (Spearman correlation of the expected-gain score per query).
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import torch

from shopsearch.ranking.crossenc import GAINS, PairModel, load_tokenizer, tokenize
from shopsearch.retrieval.common import models_dir

THREADS = 8


class _Wrap(torch.nn.Module):
    def __init__(self, m: PairModel):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask, token_type_ids):
        out = self.m(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
        )
        return out["kd"].float().softmax(-1) @ GAINS  # expected gain, as the service uses


def export(student: str) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    d = models_dir() / student
    model, meta = PairModel.load(d, device="cpu")
    tok = load_tokenizer(meta["base"])
    enc = tokenize(
        tok, ["black running shoes"] * 2, ["some product title | brand | bullets"] * 2, 128, "cpu"
    )
    w = _Wrap(model).eval()
    torch.onnx.export(
        w, (enc["input_ids"], enc["attention_mask"], enc["token_type_ids"]), str(d / "student.onnx"),
        input_names=["input_ids", "attention_mask", "token_type_ids"], output_names=["score"],
        dynamic_axes={k: {0: "batch", 1: "seq"} for k in ("input_ids", "attention_mask", "token_type_ids")} | {"score": {0: "batch"}},
        opset_version=17, dynamo=False,
    )  # fmt: skip
    quantize_dynamic(
        str(d / "student.onnx"), str(d / "student.int8.onnx"), weight_type=QuantType.QInt8
    )
    print("exported", d / "student.onnx", d / "student.int8.onnx")


class OnnxStudent:
    def __init__(self, student: str, int8: bool = True, threads: int = THREADS):
        import onnxruntime as ort

        d = models_dir() / student
        _, meta = PairModel.load(d, device="cpu")
        self.tok = load_tokenizer(meta["base"])
        self.max_len = meta["max_len"]
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(
            str(d / ("student.int8.onnx" if int8 else "student.onnx")),
            so,
            providers=["CPUExecutionProvider"],
        )

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        enc = self.tok(
            [query] * len(texts),
            texts,
            truncation="only_second",
            max_length=self.max_len,
            padding=True,
            return_tensors="np",
        )
        feed = {
            k: enc[k].astype(np.int64) for k in ("input_ids", "attention_mask", "token_type_ids")
        }
        return self.sess.run(["score"], feed)[0]


def bench(student: str, n_queries: int = 200) -> None:
    import polars as pl
    from scipy.stats import spearmanr

    from shopsearch.data import load_split
    from shopsearch.retrieval.common import load_corpus, load_run

    torch.set_num_threads(THREADS)
    queries, _ = load_split("val")
    queries = queries.sample(n=n_queries, seed=0)
    run = load_run("hybrid_ft_judged_i_s0", "val", k=20)
    text = dict(
        zip(
            *load_corpus().select("product_id", "text").to_dict(as_series=False).values(),
            strict=True,
        )
    )
    model, meta = PairModel.load(models_dir() / student, device="cpu")
    tok = load_tokenizer(meta["base"])
    sessions = {
        "onnx fp32": OnnxStudent(student, int8=False),
        "onnx int8": OnnxStudent(student, int8=True),
    }
    for k in (10, 20):
        times = {name: [] for name in ("torch fp32", *sessions)}
        rhos = {name: [] for name in sessions}
        for qid, q in zip(queries["query_id"].to_list(), queries["query"].to_list(), strict=True):
            pids = run.filter((pl.col("query_id") == qid) & (pl.col("rank") <= k))[
                "product_id"
            ].to_list()
            texts = [text[p] or "" for p in pids]
            if len(texts) < 3:
                continue
            t0 = time.perf_counter()
            with torch.inference_mode():
                enc = tokenize(tok, [q] * len(texts), texts, meta["max_len"], "cpu")
                ref = (model(**enc)["kd"].float().softmax(-1) @ GAINS).numpy()
            times["torch fp32"].append((time.perf_counter() - t0) * 1000)
            for name, s in sessions.items():
                t0 = time.perf_counter()
                out = s.score(q, texts)
                times[name].append((time.perf_counter() - t0) * 1000)
                rhos[name].append(spearmanr(ref, out).statistic)
        for name, v in times.items():
            extra = f", Spearman vs torch {np.nanmean(rhos[name]):.4f}" if name in rhos else ""
            print(
                f"k={k} {name}: p50 {np.percentile(v, 50):.1f} ms, p95 {np.percentile(v, 95):.1f} ms{extra}"
            )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="ONNX student on CPU (v2 item 9)")
    p.add_argument("cmd", choices=["export", "bench"])
    p.add_argument("--student", default="student_s0")
    args = p.parse_args(argv)
    export(args.student) if args.cmd == "export" else bench(args.student)
    return 0


if __name__ == "__main__":
    sys.exit(main())
