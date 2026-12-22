"""Pluggable LLM clients for the assistant.

* ``ClaudeLLM``: Claude through the official Anthropic SDK (used when credentials exist:
  ``ANTHROPIC_API_KEY`` or an ``ant auth login`` profile). JSON planning uses structured outputs
  (``output_config.format``), so the plan is valid JSON by construction. Server-side refusal
  fallbacks are enabled (``fallbacks="default"``).
* ``LocalLLM``: an open instruction-tuned model run with transformers (default
  Qwen/Qwen2.5-3B-Instruct, greedy decoding, so answers are reproducible).
* ``MockLLM``: deterministic, no model; used by the tests and CI to check the plumbing.

All clients expose ``complete(prompt, max_tokens) -> Completion`` and
``complete_json(prompt, schema, max_tokens) -> Completion`` (text is the JSON string).
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    seconds: float


class ClaudeLLM:
    name = "claude"

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low"):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model
        self.effort = effort

    def _call(self, prompt: str, max_tokens: int, output_config: dict) -> Completion:
        t0 = time.perf_counter()
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config=output_config,
            messages=[{"role": "user", "content": prompt}],
        )
        if resp.stop_reason == "refusal":
            raise RuntimeError(f"model refused: {resp.stop_details}")
        text = "".join(b.text for b in resp.content if b.type == "text")
        return Completion(
            text, resp.usage.input_tokens, resp.usage.output_tokens, time.perf_counter() - t0
        )

    def complete(self, prompt: str, max_tokens: int = 2000) -> Completion:
        return self._call(prompt, max_tokens, {"effort": self.effort})

    def complete_json(self, prompt: str, schema: dict, max_tokens: int = 2000) -> Completion:
        return self._call(
            prompt,
            max_tokens,
            {"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
        )


class LocalLLM:
    name = "local"

    def __init__(self, model: str = "Qwen/Qwen2.5-3B-Instruct", device: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model
        self.tok = AutoTokenizer.from_pretrained(model)
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=dtype).to(self.device).eval()

    def complete(self, prompt: str, max_tokens: int = 300) -> Completion:
        t0 = time.perf_counter()
        msgs = [{"role": "user", "content": prompt}]
        ids = self.tok.apply_chat_template(
            msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True
        )
        ids = {k: v.to(self.device) for k, v in ids.items()}
        with self.torch.inference_mode():
            out = self.model.generate(
                **ids,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=self.tok.eos_token_id,
            )
        new = out[0, ids["input_ids"].shape[1] :]
        text = self.tok.decode(new, skip_special_tokens=True).strip()
        return Completion(
            text, int(ids["input_ids"].shape[1]), int(new.shape[0]), time.perf_counter() - t0
        )

    def complete_json(self, prompt: str, schema: dict, max_tokens: int = 200) -> Completion:
        c = self.complete(prompt, max_tokens)
        m = re.search(r"\{.*\}", c.text, flags=re.S)  # the caller validates against the schema
        return Completion(m.group(0) if m else c.text, c.input_tokens, c.output_tokens, c.seconds)


class MockLLM:
    """Plans the request itself as one query; recommends the first card(s) by title."""

    name = "mock"

    def __init__(self, behaviour: str = "good"):
        self.behaviour = behaviour  # good | hallucinate_id | bad_attribute | abstain

    def complete(self, prompt: str, max_tokens: int = 300) -> Completion:
        cards = re.findall(r"^\[(?P<id>[^\]]+)\] (?P<title>.*)$", prompt, flags=re.M)
        if self.behaviour == "abstain" or not cards:
            text = "I couldn't find a good match among the results."
        elif self.behaviour == "hallucinate_id":
            text = (
                f"Try {cards[0][1][:40]} [{cards[0][0]}] or the deluxe model [B0NOTREAL0] or [42]."
            )
        elif self.behaviour == "bad_attribute":
            text = f"The {cards[0][1][:40]} in purple leather [{cards[0][0]}] is a good pick."
        else:
            text = " ".join(f"{t[:40]} [{i}]." for i, t in cards[:2])
        return Completion(text, len(prompt) // 4, len(text) // 4, 0.0)

    def complete_json(self, prompt: str, schema: dict, max_tokens: int = 200) -> Completion:
        m = re.search(r"Shopper request: (.*)$", prompt, flags=re.M)
        return Completion(json.dumps({"queries": [m.group(1).strip() if m else ""]}), 10, 10, 0.0)


def free_gpu_mib() -> int:
    """Free memory as nvidia-smi reports it (torch's view is unreliable on a shared WDDM GPU)."""
    import subprocess

    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout.split(",")
        return int(out[0]) - int(out[1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return 0


def make_llm(kind: str | None = None):
    kind = kind or os.environ.get("SHOPSEARCH_LLM", "local")
    if kind == "claude":
        return ClaudeLLM()
    if kind == "mock":
        return MockLLM()
    model = os.environ.get("SHOPSEARCH_LOCAL_LLM")
    if not model:
        # 3B needs ~7 GB with its KV cache; on the shared GPU fall back to 1.5B when it won't fit.
        model = (
            "Qwen/Qwen2.5-3B-Instruct" if free_gpu_mib() >= 9000 else "Qwen/Qwen2.5-1.5B-Instruct"
        )
    llm = LocalLLM(model)
    llm.name = f"local:{model}"
    print(f"assistant LLM: {model}", flush=True)
    return llm
