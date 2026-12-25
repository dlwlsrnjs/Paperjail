"""Template registry: each template lives in docgen/templates/<id>/ with
meta.yaml (description, domain keywords, field schema + defaults) and
template.html.j2 (HTML backend) or template.tex.j2 (LaTeX backend)."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
TEMPLATE_DIR = ROOT / "templates"
ASSET_DIR = ROOT.parent / "assets"


@dataclass
class Template:
    id: str
    path: Path
    name: str
    doc_type: str            # paper | journal | news | gov_notice | report
    backend: str             # html | latex
    description: str
    keywords: list[str]
    fields: dict             # field name -> {type, desc, default}
    page: dict = field(default_factory=dict)

    def defaults(self) -> dict:
        return {k: copy.deepcopy(v.get("default")) for k, v in self.fields.items()}

    def schema_for_llm(self) -> dict:
        return {k: {"type": v.get("type", "str"), "desc": v.get("desc", "")}
                for k, v in self.fields.items()
                if not v.get("asset") and v.get("llm", True)}


def load_all() -> dict[str, Template]:
    out = {}
    for meta in sorted(TEMPLATE_DIR.glob("*/meta.yaml")):
        m = yaml.safe_load(meta.read_text(encoding="utf-8"))
        tid = meta.parent.name
        out[tid] = Template(
            id=tid, path=meta.parent, name=m["name"], doc_type=m["doc_type"],
            backend=m.get("backend", "html"), description=m.get("description", ""),
            keywords=m.get("keywords", []), fields=m.get("fields", {}),
            page=m.get("page", {}),
        )
    # One maintained first-fold implementation, independently addressable
    # publisher template IDs.  Profile defaults are later replaced by the
    # reference assets/screenshots enumerated in configs/venue_sites.yaml.
    from .venue_profiles import load_venue_profiles
    base = out.get("venue_portal")
    if base:
        for tid, profile in load_venue_profiles().items():
            fields = copy.deepcopy(base.fields)
            mapping = {
                "site_name": "site_name", "header_bg": "header_bg",
                "header_fg": "header_fg", "nav_bg": "nav_bg",
                "nav_fg": "nav_fg", "venue_bg": "venue_bg",
                "venue_fg": "venue_fg", "page_bg": "page_bg",
                "article_bg": "article_bg", "accent": "accent",
                "article_width": "article_width", "theme_class": "theme_class",
                "logo_path": "publisher_logo",
                "secondary_logo_path": "secondary_logo",
                "journal_logo_path": "journal_logo", "nav": "nav",
                "journal_mark_text": "journal_mark_text",
                "journal_mark_variant": "journal_mark_variant",
            }
            for source, target in mapping.items():
                if source in profile and target in fields:
                    fields[target]["default"] = copy.deepcopy(profile[source])
            out[tid] = Template(
                id=tid, path=base.path, name=f"{profile['site_name']} article page",
                doc_type=base.doc_type, backend=base.backend,
                description=base.description, keywords=base.keywords,
                fields=fields, page=copy.deepcopy(base.page),
            )
    return out


def get(tid: str) -> Template:
    t = load_all()
    if tid not in t:
        raise KeyError(f"unknown template '{tid}'. available: {', '.join(t)}")
    return t[tid]
