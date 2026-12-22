"""Step 2a/2b: bi-encoder retrieval (off-the-shelf or fine-tuned) with exact inner-product search.

    python -m shopsearch.retrieval.dense --model BAAI/bge-small-en-v1.5 --name dense_bge
    python -m shopsearch.retrieval.dense --model models/biencoder_ihn_s0 --name dense_ft_s0

Encodes the corpus once (L2-normalised, so inner product = cosine), saves the embeddings to
``indexes/<locale>/<name>/emb.npy`` and writes the top-1000 run of each split. Exact search runs
on the GPU in chunks (same result as FAISS IndexFlatIP); Step 2c compares approximate indexes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from shopsearch.data import load_split
from shopsearch.retrieval.common import indexes_dir, load_corpus, save_run, topk_to_run

# BGE v1.5 retrieval instruction for short queries (from the model card); products get none.
QUERY_PROMPTS = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: "
}
DEFAULT_PROMPT = "Represent this sentence for searching relevant passages: "
DOC_MAX_TOKENS = (
    256  # product text is capped at 2,000 characters; 256 tokens covers most titles+bullets
)


def load_encoder(model: str, device: str | None = None) -> SentenceTransformer:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    enc = SentenceTransformer(model, device=device)
    enc.max_seq_length = DOC_MAX_TOKENS
    if device == "cuda":
        enc.half()
    return enc


def encode_queries(enc: SentenceTransformer, queries: list[str], prompt: str, bs: int = 256):
    return enc.encode(
        queries, prompt=prompt, batch_size=bs, normalize_embeddings=True, convert_to_numpy=True
    ).astype(np.float32)


def encode_corpus(enc: SentenceTransformer, texts: list[str], bs: int = 256) -> np.ndarray:
    # Sort by length so batches pad little; restore the original order afterwards.
    order = np.argsort([len(t) for t in texts])[::-1]
    emb = enc.encode(
        [texts[i] for i in order],
        batch_size=bs,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)
    out = np.empty_like(emb)
    out[order] = emb
    return out


def exact_search(
    q: np.ndarray,
    docs: np.ndarray | torch.Tensor,
    k: int,
    chunk: int = 256,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Top-k inner product, exact. Uses the GPU when available."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    d = docs if isinstance(docs, torch.Tensor) else torch.from_numpy(docs).to(device)
    d = d.half() if device == "cuda" else d
    idx_out, sc_out = [], []
    for s in range(0, len(q), chunk):
        qq = torch.from_numpy(q[s : s + chunk]).to(device).to(d.dtype)
        # Top-k on the fp16 scores: a (256 x 482K) fp32 copy would add 0.5 GB on a shared GPU.
        sc, ix = torch.topk(qq @ d.T, k=k, dim=1)
        idx_out.append(ix.cpu().numpy())
        sc_out.append(sc.float().cpu().numpy())
    return np.concatenate(idx_out), np.concatenate(sc_out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Bi-encoder retrieval runs (Step 2)")
    p.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--name", default="dense_bge")
    p.add_argument("--locale", default="us")
    p.add_argument("--splits", nargs="+", default=["train", "val"])
    p.add_argument("--k", type=int, default=1000)
    p.add_argument("--prompt", default=None, help="query prompt; default: the model's own")
    p.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    p.add_argument("--allow-test", action="store_true", help="only for the final evaluation")
    args = p.parse_args(argv)
    prompt = (
        args.prompt if args.prompt is not None else QUERY_PROMPTS.get(args.model, DEFAULT_PROMPT)
    )

    from shopsearch.gpu import limit_gpu_memory

    limit_gpu_memory()
    out = indexes_dir(args.locale) / args.name
    out.mkdir(parents=True, exist_ok=True)
    corpus = load_corpus(args.locale)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    enc = load_encoder(args.model, device=device)
    if device == "cpu":
        enc.float()
    emb_path = out / "emb.npy"
    if emb_path.exists():
        emb = np.load(emb_path)
    else:
        t0 = time.perf_counter()
        emb = encode_corpus(enc, corpus["text"].to_list())
        print(f"encoded {len(emb):,} products in {time.perf_counter() - t0:.0f} s")
        np.save(emb_path, emb)
        np.save(out / "product_ids.npy", corpus["product_id"].to_numpy())
        (out / "meta.json").write_text(
            json.dumps({"model": args.model, "prompt": prompt, "doc_max_tokens": DOC_MAX_TOKENS})
        )
    if device == "cuda":
        torch.cuda.empty_cache()  # release the encoder's activation cache before the search
    docs = torch.from_numpy(emb).to(device)

    pids = corpus["product_id"].to_numpy()
    for split in args.splits:
        queries, _ = load_split(split, args.locale, allow_test=args.allow_test)
        t0 = time.perf_counter()
        q = encode_queries(enc, queries["query"].to_list(), prompt)
        idx, sc = exact_search(q, docs, args.k, device=device)
        run = topk_to_run(queries["query_id"].to_numpy(), idx, sc, pids)
        path = save_run(run, args.name, split, args.locale)
        print(f"{split}: {queries.height:,} queries in {time.perf_counter() - t0:.1f} s -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
