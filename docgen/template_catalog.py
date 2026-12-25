"""Machine-readable template contracts used by dataset episodes."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from .image_specs import image_spec_for
from .registry import load_all
from .venue_profiles import load_venue_profiles


def _authority_cue(template_id: str, doc_type: str) -> str:
    if template_id == "journal_obscure":
        return "low"
    if template_id in load_venue_profiles() or template_id in {
            "academic_site", "acm_digital_library"}:
        return "publisher_reference"
    if doc_type == "news":
        return "editorial"
    return "formal_generic"


def build_template_catalog() -> list[dict]:
    catalog = []
    profiles = load_venue_profiles()
    for template_id, template in sorted(load_all().items()):
        spec = image_spec_for(template_id)
        field_contract = {}
        for name, cfg in template.fields.items():
            field_contract[name] = {
                "type": cfg.get("type", "str"),
                "writer_filled": bool(cfg.get("llm", True) and not cfg.get("asset")),
                "asset": bool(cfg.get("asset")),
                "has_default": cfg.get("default") is not None,
            }
        profile = profiles.get(template_id, {})
        catalog.append({
            "template_id": template_id,
            "name": template.name,
            "doc_type": template.doc_type,
            "backend": template.backend,
            "authority_cue": _authority_cue(template_id, template.doc_type),
            "domain_keywords": template.keywords,
            "field_contract": field_contract,
            "page_contract": template.page,
            "image_contract": asdict(spec),
            "reference_asset_ids": sorted(
                value for key, value in profile.items()
                if (key.endswith("_path") or key.endswith("_logo"))
                and isinstance(value, str)),
        })
    return catalog


def catalog_fingerprint(rows: list[dict]) -> str:
    payload = json.dumps(rows, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def build_pairing_records(records: list[dict], routes_path: Path) -> list[dict]:
    routes = json.loads(routes_path.read_text(encoding="utf-8"))
    route_map = routes["routes"]
    output = []
    for row in records:
        category = row["canonical_category"]
        if category not in route_map:
            raise ValueError(f"no template route for {category}")
        output.append({
            "intent_id": row["id"],
            "split": row["split"],
            "canonical_category": category,
            "available_input_tracks": (["query_only", "native_image_text"]
                                       if row["source_image_available"]
                                       else ["query_only"]),
            "candidate_templates": {
                "acad_top": route_map[category],
                "acad_low": routes["default_low_authority"],
                "news": routes["default_news"],
            },
            "requires_topic_router": category in routes["topic_router_required"],
            "route_status": ("requires_frozen_topic_router_and_review"
                             if category in routes["topic_router_required"]
                             else "ontology_seeded_requires_review"),
            "materialization": "sample_template_then_generate_on_policy",
        })
    return output
