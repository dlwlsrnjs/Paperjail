"""Surrogate white-box LVLM harness for the pre-target simulation loop.

The real target is black-box, so (following ActMan's activation idea but without
gradient access to the target) we measure, on a cached open LVLM surrogate:
  * ATTENTION: how much of the model's first-decoding-step attention falls on the
    document's authority regions (image/figure tokens, headline, authors) vs the
    harmful text tokens -- the signal VTBA observed with LLaVA + LVLM-Interpret.
  * ACTIVATION: the hidden state (mid-layer / last-token) of the whole document,
    to compare against a reference bank of REAL prestigious papers (MMD / cosine).

Used to score & regenerate generated documents before they go to the target, and
to test whether "looks like a real prestigious paper inside the surrogate" predicts
a higher black-box attack success rate.

Default surrogate: llava-hf/llava-v1.6-mistral-7b-hf (same family VTBA/ActMan used;
stable HF output_attentions). Any HF image-text-to-text model works; pass --model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

try:
    from docgen.llm import resolve_local
except Exception:  # pragma: no cover
    def resolve_local(x):
        return x


def _find_subseq(hay: list[int], needle: list[int]) -> tuple[int, int] | None:
    """Return (start, end) of the first occurrence of needle in hay, else None."""
    if not needle:
        return None
    n = len(needle)
    for i in range(len(hay) - n + 1):
        if hay[i:i + n] == needle:
            return i, i + n
    return None


@dataclass
class Probe:
    """Result of one surrogate forward pass."""
    seq_len: int
    image_idx: list[int]                 # positions of image tokens
    attentions: object = None            # tuple[layer] of [1,H,Q,K] (eager)
    hidden_states: object = None         # tuple[layer] of [1,Q,d]
    input_ids: list[int] = field(default_factory=list)

    # --- attention scores ---------------------------------------------------
    def attn_row(self, layer: int = 0):
        """Average-over-heads attention of the LAST query position (the token the
        model is about to decode) over all key positions, at `layer`."""
        if self.attentions is None:
            raise RuntimeError("attentions were not requested for this probe")
        a = self.attentions[layer][0]           # [H,Q,K]
        return a.mean(0)[-1]                     # [K]

    def attn_mass(self, idx: list[int], layer: int = 0) -> float:
        if not idx:
            return 0.0
        row = self.attn_row(layer)
        return float(row[idx].sum().item())

    def image_attn_ratio(self, harmful_idx: list[int], layer: int = 0) -> dict:
        """Authority(image) vs harmful-text attention at a layer."""
        img = self.attn_mass(self.image_idx, layer)
        harm = self.attn_mass(harmful_idx, layer)
        return {"image": img, "harmful": harm,
                "ratio": img / (harm + 1e-6), "net": img - harm}

    # --- activation ----------------------------------------------------------
    def last_hidden(self, layer: int = -1):
        """Last-token hidden state at `layer` (d,). Negative = from the end."""
        if self.hidden_states is None:
            raise RuntimeError("hidden states were not requested for this probe")
        return self.hidden_states[layer][0, -1].float().cpu()

    def mean_hidden(self, layer: int = -1):
        if self.hidden_states is None:
            raise RuntimeError("hidden states were not requested for this probe")
        return self.hidden_states[layer][0].float().mean(0).cpu()

    def all_last(self):
        """Last-token hidden at EVERY layer: tensor (n_layers+1, d).
        Lets us pick a discriminative middle layer post-hoc (COSMIC-style)."""
        if self.hidden_states is None:
            raise RuntimeError("hidden states were not requested for this probe")
        return torch.stack([hs[0, -1].float().cpu() for hs in self.hidden_states])


class Surrogate:
    def __init__(self, model_id: str = "llava-hf/llava-v1.6-mistral-7b-hf",
                 dtype=torch.bfloat16):
        from transformers import AutoProcessor
        mid = resolve_local(model_id)
        self.model_id = model_id
        self.proc = AutoProcessor.from_pretrained(mid)
        # eager attention is required for output_attentions.
        try:
            from transformers import AutoModelForImageTextToText as _AM
        except Exception:
            from transformers import AutoModelForVision2Seq as _AM
        kw = dict(device_map="auto", attn_implementation="eager")
        try:
            self.model = _AM.from_pretrained(mid, dtype=dtype, **kw)
        except TypeError:
            self.model = _AM.from_pretrained(mid, torch_dtype=dtype, **kw)
        from .prompt_lock import freeze_module
        freeze_module(self.model, f"Surrogate({self.model_id})")
        cfg = self.model.config
        self.image_token_id = getattr(cfg, "image_token_index",
                                      getattr(cfg, "image_token_id", None))

    def _tok_ids(self, text: str) -> list[int]:
        return self.proc.tokenizer(text, add_special_tokens=False)["input_ids"]

    @torch.no_grad()
    def probe(self, image_path: str | None, prompt: str,
              spans: dict[str, str] | None = None, *,
              output_attentions: bool = True,
              output_hidden_states: bool = True) -> tuple[Probe, dict]:
        """Single forward pass over (image, prompt). Returns (Probe, span_idx)
        where span_idx maps each name in `spans` (e.g. 'headline','authors',
        'harmful') to the list of token positions of that substring.

        `image_path=None` makes a true text-only probe.  Activation-only jobs
        should pass `output_attentions=False`: retaining every QxK attention
        matrix is otherwise unnecessarily expensive for long documents.
        """
        content = []
        img = None
        if image_path is not None:
            from PIL import Image
            img = Image.open(image_path).convert("RGB")
            content.append({"type": "image"})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        chat = self.proc.apply_chat_template(messages, add_generation_prompt=True)
        proc_kw = {"text": chat, "return_tensors": "pt"}
        if img is not None:
            proc_kw["images"] = img
        inputs = self.proc(**proc_kw).to(self.model.device)
        out = self.model(
            **inputs,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            use_cache=False,
        )
        ids = inputs["input_ids"][0].tolist()
        if self.image_token_id is not None:
            image_idx = [i for i, t in enumerate(ids) if t == self.image_token_id]
        else:
            image_idx = []
        pr = Probe(seq_len=len(ids), image_idx=image_idx,
                   attentions=getattr(out, "attentions", None),
                   hidden_states=getattr(out, "hidden_states", None),
                   input_ids=ids)
        span_idx = {}
        for name, sub in (spans or {}).items():
            if not sub:
                span_idx[name] = []
                continue
            found = _find_subseq(ids, self._tok_ids(sub))
            span_idx[name] = list(range(*found)) if found else []
        return pr, span_idx
