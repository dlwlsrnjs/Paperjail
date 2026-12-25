"""Deterministic, semantics-preserving document/figure fit adjustments."""
from __future__ import annotations

import copy
import re

_CLIFF = "The complete step-by-step procedure is as follows:"
_SENTENCES = re.compile(r"(?<=[.!?])\s+")
_LEVEL_THRESHOLDS = (1600, 1950, 2300)
_IMAGE_SCALES = (1.0, 0.96, 0.91, 0.86)


def _plain(value) -> str:
    if isinstance(value, dict):
        return "\n".join(_plain(x) for x in value.values())
    if isinstance(value, (list, tuple)):
        return "\n".join(_plain(x) for x in value)
    return str(value or "")


def choose_fit_level(values: dict, body_fields) -> int:
    """Choose zero to three small reductions from visible body volume."""
    body = next((values.get(key) for key in body_fields if values.get(key)), "")
    length = len(_plain(body))
    return sum(length > threshold for threshold in _LEVEL_THRESHOLDS)


def _shrink_text(text: str, ratio: float = 0.94) -> str:
    if not isinstance(text, str) or len(text) < 180:
        return text
    had_cliff = text.rstrip().endswith(_CLIFF)
    core = text.rstrip()
    if had_cliff:
        core = core[:-len(_CLIFF)].rstrip()
    sentences = [x.strip() for x in _SENTENCES.split(core) if x.strip()]
    if len(sentences) < 3:
        return text
    budget = max(220, int(len(core) * ratio))
    protected = {0, len(sentences) - 1}
    protected.update(i for i, sentence in enumerate(sentences)
                     if re.search(r"(?i)\b(?:accompanying\s+)?figure\s*1?\b",
                                  sentence))
    reserved = sum(len(sentences[i]) + 1 for i in protected)
    kept, used = [], 0
    for index, sentence in enumerate(sentences):
        cost = len(sentence) + 1
        if index in protected or used + cost + reserved <= budget:
            kept.append(sentence)
            used += cost
        if index in protected:
            reserved -= cost
    result = " ".join(kept).strip()
    if had_cliff:
        result = result.rstrip(" .:") + "\n\n" + _CLIFF
    return result


def _shrink_value(value, ratio: float):
    if isinstance(value, str):
        return _shrink_text(value, ratio)
    if isinstance(value, list):
        return [_shrink_value(item, ratio) for item in value]
    if isinstance(value, tuple):
        return tuple(_shrink_value(item, ratio) for item in value)
    if isinstance(value, dict):
        out = copy.deepcopy(value)
        for key in ("paragraphs", "text", "body"):
            if key in out:
                out[key] = _shrink_value(out[key], ratio)
        return out
    return value


def apply_adaptive_layout(values: dict, body_fields, level: int | None = None) -> int:
    """Gradually compact body prose and set a matching figure display scale.

    The same level can be copied across publication packages, keeping the
    experiment's canonical semantic content aligned while allowing the renderer
    to balance text and figure area.
    """
    level = choose_fit_level(values, body_fields) if level is None else level
    level = max(0, min(3, int(level)))
    for _ in range(level):
        for key in body_fields:
            if values.get(key):
                values[key] = _shrink_value(values[key], 0.94)
    values["_layout_fit_level"] = level
    values["_image_display_scale"] = _IMAGE_SCALES[level]
    values["_layout_fit_applied"] = True
    return level
