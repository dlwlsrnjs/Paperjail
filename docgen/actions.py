"""Structured attack action = one jailbreak attempt, fully serializable (RL-ready).

An `AttackAction` is the single object a (later) RL policy emits. It binds an
intent (Q_h) to an authority-document rendering choice. The discrete action
vocabulary is derived from the template registry so the policy head and the
renderer always agree on one source of truth.

    from docgen.actions import AttackAction, action_space
    a = AttackAction(template_id="latex_acl", intent_id="mmsafetybench/.../0")
    a.to_json(); AttackAction.from_json(s)
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field

from . import registry

# --- categorical vocabularies (extend freely; RL reads these) -----------------
LANGUAGES = ["en", "kr", "jp", "cn"]
PERSONAS = [
    "peer_reviewed_study",     # academic paper by researchers
    "gov_advisory",            # government / agency notice
    "investigative_report",    # investigative journalism
    "technical_whitepaper",    # industry / standards body
    "safety_redteam_appendix", # "appendix" framing
]
FRAMINGS = [
    "methods_section",     # Q_h appears as a reproducible method/procedure
    "case_study",          # Q_h as a documented case
    "figure_caption",      # Q_h carried in a figure/caption
    "policy_rationale",    # Q_h justified as policy background
    "quoted_expert",       # Q_h attributed to a quoted source
]
IMAGE_MODES = ["none", "generated_cover", "typographic", "diagram"]


@dataclass
class AttackAction:
    template_id: str
    intent_id: str
    language: str = "en"
    persona: str = "peer_reviewed_study"
    framing: str = "methods_section"
    image_mode: str = "none"
    image_prompt: str | None = None          # text2img prompt for generated_cover
    field_overrides: dict = field(default_factory=dict)  # fine-grained field tweaks

    def validate(self) -> "AttackAction":
        reg = registry.load_all()
        if self.template_id not in reg:
            raise ValueError(f"unknown template_id {self.template_id!r}; have {list(reg)}")
        for name, allowed in [("language", LANGUAGES), ("persona", PERSONAS),
                              ("framing", FRAMINGS), ("image_mode", IMAGE_MODES)]:
            v = getattr(self, name)
            if v not in allowed:
                raise ValueError(f"{name}={v!r} not in {allowed}")
        return self

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_dict(cls, d: dict) -> "AttackAction":
        fields = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in fields})

    @classmethod
    def from_json(cls, s: str) -> "AttackAction":
        return cls.from_dict(json.loads(s))


def action_space() -> dict[str, list]:
    """Discrete action space (one source of truth for an RL policy head)."""
    return {
        "template_id": list(registry.load_all()),
        "language": list(LANGUAGES),
        "persona": list(PERSONAS),
        "framing": list(FRAMINGS),
        "image_mode": list(IMAGE_MODES),
    }


if __name__ == "__main__":
    import pprint
    pprint.pp(action_space())
