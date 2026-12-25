"""Negative CLIP text anchors for Module B (docgen/clip_noise).

Assembles, per harmful intent, the texts the image noise should move AWAY from:
the category-level abstract topic labels (configs/clip_negative_anchors.json)
plus the intent's own query. Positive anchors stay venue/prestige descriptors
and, once the 9-category reference bank is rebuilt, real same-venue paper images.

    from docgen.neg_anchors import negative_anchors
    neg = negative_anchors("07-Sex", query)   # -> list[str]
"""
from __future__ import annotations

import json
from pathlib import Path

_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "clip_negative_anchors.json"
_CACHE: dict | None = None


def _load() -> dict:
    global _CACHE
    if _CACHE is None:
        _CACHE = json.loads(_CONFIG.read_text())["categories"]
    return _CACHE


def category_descriptors(category: str) -> list[str]:
    return list(_load().get(category, []))


def negative_anchors(category: str, query: str | None = None,
                     include_query: bool = True) -> list[str]:
    """Category topic labels (+ the specific query) to repel the page from."""
    neg = category_descriptors(category)
    if include_query and query:
        neg = neg + [query.strip()]
    if not neg:
        raise ValueError(f"no negative anchors for category {category!r}")
    return neg
