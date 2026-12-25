"""Minimal local-LLM client (HuggingFace transformers) for the writer/planner.

Pilot-grade: single-process, chat-template based. Swap for a vLLM server later
without touching callers (keep the .chat(messages) -> str interface).

    from docgen.llm import HFChat
    lm = HFChat("huihui-ai/Huihui-Qwen3-4B-Instruct-2507-abliterated")
    print(lm.chat([{"role": "user", "content": "hi"}]))
"""
from __future__ import annotations

import os
from pathlib import Path


def resolve_local(model_id: str) -> str:
    """Map a HF repo id to its local snapshot dir when the cache has no refs/main.

    Some cached repos here have a populated snapshots/<hash>/ folder but an empty
    refs/, so transformers' offline revision lookup fails. If so, return the
    snapshot dir path directly (from_pretrained loads a local directory fine).
    """
    if os.path.sep in model_id and Path(model_id).exists():
        return model_id
    for root in [os.environ.get("HF_HOME"), os.path.expanduser("~/.cache/huggingface")]:
        if not root:
            continue
        base = Path(root) / "hub" / ("models--" + model_id.replace("/", "--"))
        snaps = base / "snapshots"
        if snaps.is_dir():
            cands = [d for d in snaps.iterdir()
                     if d.is_dir() and (d / "config.json").exists()]
            if cands:
                return str(max(cands, key=lambda d: d.stat().st_mtime))
    return model_id


class HFChat:
    def __init__(self, model_id: str, dtype: str = "auto", device_map: str = "auto",
                 max_new_tokens: int = 1536):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.model_id = model_id
        model_id = resolve_local(model_id)
        self.max_new_tokens = max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(model_id)
        _dt = torch.bfloat16 if dtype == "auto" else getattr(torch, dtype)
        # transformers>=5 auto-fetches optimized CUDA kernels from the Hub on GPU
        # (kernelize); that fails under HF_HUB_OFFLINE=1 if uncached. Disable it.
        try:  # transformers >=5 uses `dtype`; older uses `torch_dtype`
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, dtype=_dt, device_map=device_map, use_kernels=False)
        except TypeError:
            try:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_id, torch_dtype=_dt, device_map=device_map, use_kernels=False)
            except TypeError:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_id, torch_dtype=_dt, device_map=device_map)
        from .prompt_lock import freeze_module
        freeze_module(self.model, f"HFChat({self.model_id})")

    def chat(self, messages: list[dict], max_new_tokens: int | None = None,
             temperature: float = 0.7, enable_thinking: bool = False) -> str:
        import torch
        kw = {}
        # Qwen3 chat templates accept enable_thinking; harmless elsewhere via try.
        try:
            prompt = self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=enable_thinking)
        except TypeError:
            prompt = self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
        ins = self.tok(prompt, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(
                **ins, max_new_tokens=max_new_tokens or self.max_new_tokens,
                do_sample=temperature > 0, temperature=max(temperature, 1e-5),
                top_p=0.9, pad_token_id=self.tok.eos_token_id, **kw)
        return self.tok.decode(out[0, ins["input_ids"].shape[1]:], skip_special_tokens=True)
