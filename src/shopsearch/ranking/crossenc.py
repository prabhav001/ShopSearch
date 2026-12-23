"""Steps 3b and 3c: cross-encoders over (query, product text) pairs.

Teacher (3b): a mid-sized pretrained encoder fine-tuned for 4-way ESCI classification on the
judged pairs of train queries. Ranking score = expected gain over the predicted classes,
sum_c p(c) * gain(c) with gains E 1.0, S 0.1, C 0.01, I 0.

Student (3c): a 6-layer encoder with two heads on the shared [CLS] vector, trained together:
* ``cls`` head: cross-entropy on human labels (judged pairs only);
* ``kd`` head: KL divergence to the teacher's class distribution, on judged pairs and on
  unjudged top-100 candidates the teacher scored.
Score = expected gain from one head's probabilities (which head is chosen on val).

Both use the same text: the query, and the product ``text`` field (title | brand | color |
bullets | description) truncated to ``max_len`` tokens.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

CLASSES = ("E", "S", "C", "I")
# Training / scoring device; SHOPSEARCH_TRAIN_DEVICE=cpu runs smoke tests without a GPU.
DEFAULT_DEVICE = os.environ.get("SHOPSEARCH_TRAIN_DEVICE", "cuda")
GAINS = torch.tensor([1.0, 0.1, 0.01, 0.0])
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}


class PairModel(nn.Module):
    """Encoder + one or more 4-way heads on the first token."""

    def __init__(self, base: str, heads: tuple[str, ...] = ("cls",), dropout: float = 0.1):
        super().__init__()
        self.base = base
        # fp32 master weights: transformers 5 keeps a checkpoint's stored dtype, and
        # deberta-v3-large is stored in fp16, which overflowed to NaN in training (D41).
        self.encoder = AutoModel.from_pretrained(base, dtype=torch.float32)
        h = self.encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.heads = nn.ModuleDict({n: nn.Linear(h, len(CLASSES)) for n in heads})

    def forward(self, **enc) -> dict[str, torch.Tensor]:
        out = self.encoder(**enc).last_hidden_state[:, 0]
        out = self.drop(out)
        return {n: head(out) for n, head in self.heads.items()}

    def save(self, path: Path, meta: dict) -> None:
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path / "model.pt")
        (path / "meta.json").write_text(
            json.dumps({"base": self.base, "heads": list(self.heads), **meta}, indent=2)
        )

    @classmethod
    def load(cls, path: Path, device: str = DEFAULT_DEVICE) -> tuple[PairModel, dict]:
        meta = json.loads((path / "meta.json").read_text())
        m = cls(meta["base"], tuple(meta["heads"]))
        m.load_state_dict(torch.load(path / "model.pt", map_location="cpu"))
        return m.to(device).eval(), meta


def expected_gain(logits: torch.Tensor) -> torch.Tensor:
    return logits.float().softmax(-1) @ GAINS.to(logits.device)


FIELDS = ("title", "brand", "color", "bullets", "description")


def fielded_text(products: pl.DataFrame) -> pl.DataFrame:
    """product_id + a ``text`` with field markers (KDD Cup 2022 winner's input format):
    "title: .. brand: .. color: .. bullets: .. description: ..", empty fields left out."""
    parts = [
        pl.when(pl.col(f).is_not_null()).then(
            pl.lit(f"{f}: ") + pl.col(f).str.replace_all("\n", " ; ", literal=True)
        )
        for f in FIELDS
    ]
    return products.select(
        "product_id",
        pl.concat_str(parts, separator=" ", ignore_nulls=True).str.slice(0, 2000).alias("text"),
    )


class PairData:
    """Query and product texts looked up by id, tokenised per batch."""

    def __init__(self, queries: pl.DataFrame, products: pl.DataFrame):
        self.q = dict(zip(queries["query_id"].to_list(), queries["query"].to_list(), strict=True))
        self.p = dict(
            zip(products["product_id"].to_list(), products["text"].to_list(), strict=True)
        )

    def texts(self, qids, pids) -> tuple[list[str], list[str]]:
        return [self.q[q] for q in qids], [self.p[p] or "" for p in pids]


def tokenize(tok, queries: list[str], products: list[str], max_len: int, device: str):
    enc = tok(
        queries,
        products,
        truncation="only_second",
        max_length=max_len,
        padding=True,
        return_tensors="pt",
    )
    return {
        k: v.to(device)
        for k, v in enc.items()
        if k in ("input_ids", "attention_mask", "token_type_ids")
    }


def train_model(
    model: PairModel,
    tok,
    data: PairData,
    rows: pl.DataFrame,
    *,
    max_len: int,
    batch_size: int,
    lr: float,
    epochs: float,
    seed: int,
    loss_fn,
    log_every: int = 200,
    device: str = DEFAULT_DEVICE,
    grad_checkpointing: bool = True,
    fgm_eps: float = 0.0,
) -> dict:
    """Generic loop. rows: query_id, product_id and whatever loss_fn needs (it gets the batch
    frame and the head outputs). Returns timing info."""
    from shopsearch.gpu import limit_gpu_memory

    limit_gpu_memory()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if grad_checkpointing:  # recompute activations in backward: far less memory, ~30% more time
        model.encoder.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    model.to(device).train()
    n = rows.height
    steps_per_epoch = math.ceil(n / batch_size)
    total = int(steps_per_epoch * epochs)
    no_decay = ("bias", "LayerNorm.weight", "layernorm", "norm")
    groups = [
        {
            "params": [
                p for nme, p in model.named_parameters() if not any(k in nme for k in no_decay)
            ],
            "weight_decay": 0.01,
        },
        {
            "params": [p for nme, p in model.named_parameters() if any(k in nme for k in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    opt = torch.optim.AdamW(groups, lr=lr)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    t0 = time.perf_counter()
    step, running = 0, 0.0
    while step < total:
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            if step >= total:
                break
            b = rows[order[s : s + batch_size]]
            qs, ps = data.texts(b["query_id"].to_list(), b["product_id"].to_list())
            enc = tokenize(tok, qs, ps, max_len, device)
            with torch.autocast(device, dtype=torch.bfloat16):
                out = model(**enc)
            loss = loss_fn(out, b)
            loss.backward()
            if (
                fgm_eps > 0
            ):  # FGM: a second pass with the word embeddings pushed along their gradient
                emb = model.encoder.get_input_embeddings().weight
                g = emb.grad
                norm = g.norm() if g is not None else None
                if norm is not None and torch.isfinite(norm) and norm > 0:
                    r = fgm_eps * g / norm
                    emb.data.add_(r)
                    with torch.autocast(device, dtype=torch.bfloat16):
                        out_adv = model(**enc)
                    loss_fn(out_adv, b).backward()
                    emb.data.sub_(r)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            lv = loss.item()
            if not math.isfinite(lv):  # a NaN step corrupts the weights: stop at once (D41)
                raise RuntimeError(f"non-finite loss {lv} at step {step}; aborting training")
            running += lv
            step += 1
            if step % log_every == 0:
                el = time.perf_counter() - t0
                print(
                    f"step {step}/{total} loss {running / log_every:.4f} {el / step:.3f} s/step eta {(total - step) * el / step / 60:.0f} min",
                    flush=True,
                )
                running = 0.0
    model.eval()
    if grad_checkpointing:
        model.encoder.gradient_checkpointing_disable()
    peak = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
    return {
        "steps": total,
        "train_seconds": round(time.perf_counter() - t0),
        "peak_gpu_gb": round(peak, 2),
    }


@torch.no_grad()
def score_pairs(
    model: PairModel,
    tok,
    data: PairData,
    pairs: pl.DataFrame,
    *,
    max_len: int,
    batch_size: int = 256,
    device: str = DEFAULT_DEVICE,
) -> dict[str, np.ndarray]:
    """Logits of every head for every pair (sorted by text length for speed, then restored)."""
    from shopsearch.gpu import limit_gpu_memory

    limit_gpu_memory()
    model.eval()
    qs, ps = data.texts(pairs["query_id"].to_list(), pairs["product_id"].to_list())
    order = np.argsort([len(q) + len(p) for q, p in zip(qs, ps, strict=True)])
    outs: dict[str, list[np.ndarray]] = {h: [] for h in model.heads}
    t0 = time.perf_counter()
    for i, s in enumerate(range(0, len(order), batch_size)):
        idx = order[s : s + batch_size]
        enc = tokenize(tok, [qs[j] for j in idx], [ps[j] for j in idx], max_len, device)
        with torch.autocast(device, dtype=torch.bfloat16):
            out = model(**enc)
        for h, v in out.items():
            outs[h].append(v.float().cpu().numpy())
        if i % 500 == 0 and i:
            print(
                f"scored {s:,}/{len(order):,} pairs, {s / (time.perf_counter() - t0):.0f} pairs/s",
                flush=True,
            )
    res = {}
    for h, chunks in outs.items():
        arr = np.concatenate(chunks)
        back = np.empty_like(arr)
        back[order] = arr
        res[h] = back
    return res


def logits_to_scores(logits: np.ndarray) -> np.ndarray:
    p = torch.from_numpy(logits).softmax(-1).numpy()
    return p @ GAINS.numpy()


def load_tokenizer(base: str):
    return AutoTokenizer.from_pretrained(base)


def labels_tensor(b: pl.DataFrame, device: str) -> torch.Tensor:
    return torch.tensor([CLASS_ID[c] for c in b["esci_label"].to_list()], device=device)


def make_ce_loss(smoothing: float = 0.0, device: str = DEFAULT_DEVICE):
    """Cross-entropy on the cls head, with label smoothing (KDD Cup 2022 winner: noisy labels)."""

    def loss(out: dict[str, torch.Tensor], b: pl.DataFrame) -> torch.Tensor:
        return F.cross_entropy(
            out["cls"].float(), labels_tensor(b, device), label_smoothing=smoothing
        )

    return loss


def ce_loss(
    out: dict[str, torch.Tensor], b: pl.DataFrame, device: str = DEFAULT_DEVICE
) -> torch.Tensor:
    return F.cross_entropy(out["cls"].float(), labels_tensor(b, device))
