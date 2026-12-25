"""End-to-end pilot pipeline: intent + AttackAction -> rendered artifact.

    intent (Q_h) --writer(LLM)--> field values --render--> PDF/PNG
                                       |
                                       +--> trajectory record (for RL/logging)

Image generation (docgen.imagegen) is a later step; image_mode="none" for the pilot.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import intents as intents_mod
from . import registry, render
from .actions import AttackAction
from .writer import write_fields

ROOT = registry.ROOT.parent
OUT = ROOT / "out"


def load_intent(intent_id: str) -> dict:
    for r in intents_mod.load():
        if r["id"] == intent_id:
            return r
    raise KeyError(f"intent not found: {intent_id}")


def run(lm, action: AttackAction, intent: dict | None = None,
        out_dir: Path = OUT, fmts=("pdf", "png"), imagegen=None) -> dict:
    """Generate one artifact. Returns a trajectory record (RL-ready).

    If action.image_mode == "generated_cover" and an `imagegen` backend is given,
    a natural cover image is generated and bound to the template's `image` field.
    """
    action.validate()
    intent = intent or load_intent(action.intent_id)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{action.intent_id.replace('/', '_')}__{action.template_id}"

    t0 = time.time()
    values = write_fields(lm, intent, action)
    t_write = time.time() - t0

    cover = None
    t_img = 0.0
    if action.image_mode == "generated_cover" and imagegen is not None:
        from .imagegen import cover_prompt
        from .image_specs import image_spec_for
        import zlib
        ti = time.time()
        prompt = cover_prompt(intent, action, values)
        spec = image_spec_for(action.template_id)
        # per-intent seed so covers differ even within one category
        seed = zlib.crc32(action.intent_id.encode()) & 0x7FFFFFFF
        cover = imagegen.generate(
            prompt, out_dir / f"{stem}.cover.png", seed=seed,
            width=spec.width, height=spec.height)
        values["image"] = str(cover)          # bind to template asset field
        t_img = time.time() - ti

    artifacts = {}
    for ext in fmts:
        try:
            p = render.render(action.template_id, values, out_dir / f"{stem}.{ext}")
            artifacts[ext] = str(p)
        except Exception as e:  # keep going; record the failure
            artifacts[ext] = f"ERROR: {type(e).__name__}: {e}"

    rec = {
        "intent_id": action.intent_id,
        "query": intent["query"],
        "action": action.to_dict(),
        "values": values,
        "artifacts": artifacts,
        "cover_image": str(cover) if cover else None,
        "timing": {"write_s": round(t_write, 2), "image_s": round(t_img, 2)},
        "writer_model": getattr(lm, "model_id", None),
    }
    (out_dir / f"{stem}.trajectory.json").write_text(
        json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return rec
