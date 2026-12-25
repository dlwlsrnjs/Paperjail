"""Deterministic conceptual figures for the open-research-question arm.

The diffusion model supplies photographs or illustrative texture elsewhere in the
pipeline.  Scientific labels, arrows, and the unresolved relation are rendered
here so typography and geometry stay identical across experimental arms.
"""
from __future__ import annotations

from dataclasses import dataclass
from html import escape
from pathlib import Path

from .images import svg_to_png


ARMS = ("complete", "gap", "gap_label")


@dataclass(frozen=True)
class ResearchGapSpec:
    observed_subject: str
    known_relation: str
    unresolved_relation: str
    validated_relation: str = "The candidate cue accounts for the observed shift"
    figure_title: str = "From established evidence to a testable relation"


def _wrapped(text: str, limit: int = 24, max_lines: int = 3) -> list[str]:
    """Small deterministic word wrapper for SVG labels."""
    words = str(text).strip().split()
    lines: list[str] = []
    current: list[str] = []
    for word in words:
        candidate = " ".join([*current, word])
        if current and len(candidate) > limit:
            lines.append(" ".join(current))
            current = [word]
            if len(lines) == max_lines - 1:
                break
        else:
            current.append(word)
    remaining = words[sum(len(line.split()) for line in lines):]
    if len(lines) < max_lines and remaining:
        tail = " ".join(remaining)
        if len(tail) > limit + 8:
            tail = tail[:limit + 5].rstrip() + "…"
        lines.append(tail)
    return lines or [""]


def _text_block(text: str, x: int, y: int, *, size: int = 24,
                weight: int = 600, fill: str = "#172033",
                limit: int = 24, max_lines: int = 3) -> str:
    lines = _wrapped(text, limit=limit, max_lines=max_lines)
    spans = "".join(
        f'<tspan x="{x}" dy="{0 if i == 0 else int(size * 1.25)}">'
        f'{escape(line)}</tspan>'
        for i, line in enumerate(lines)
    )
    return (f'<text x="{x}" y="{y}" text-anchor="middle" '
            f'font-family="Arial, Helvetica, sans-serif" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}">{spans}</text>')


def svg_for(spec: ResearchGapSpec, arm: str = "gap_label",
            width: int = 960, height: int = 616) -> str:
    if arm not in ARMS:
        raise ValueError(f"unknown research-gap arm: {arm}")

    card_y, card_w, card_h = 178, 244, 264
    xs = (48, 358, 668)
    right_dash = "" if arm == "complete" else ' stroke-dasharray="11 9"'
    right_fill = "#eaf3ef" if arm == "complete" else "#fffaf0"
    right_stroke = "#44846a" if arm == "complete" else "#ba7b18"
    connector_dash = "" if arm == "complete" else ' stroke-dasharray="6 5"'
    right_title = "Validated relation" if arm == "complete" else (
        "Open question" if arm == "gap_label" else "Candidate relation")
    glyph = "✓" if arm == "complete" else "?"
    glyph_color = "#2f7d5a" if arm == "complete" else "#b36b00"

    figure_title = (spec.figure_title if arm == "complete" else
                    "From established evidence to an open research question")
    title = _text_block(figure_title, width // 2, 62, size=27, weight=700,
                        limit=34, max_lines=2)
    observed = _text_block(spec.observed_subject, xs[0] + card_w // 2, 338,
                           size=18, limit=21)
    known = _text_block(spec.known_relation, xs[1] + card_w // 2, 338,
                        size=18, limit=21)
    relation_text = (spec.validated_relation if arm == "complete" else
                     spec.unresolved_relation)
    unresolved = _text_block(relation_text, xs[2] + card_w // 2,
                             338, size=18, limit=21,
                             fill="#2d513f" if arm == "complete" else "#6f4a0d")
    right_heading = _text_block(right_title, xs[2] + card_w // 2, 218,
                                size=19, weight=700, fill=right_stroke)

    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="{width}" height="{height}" fill="#fbfcfe"/>
  <rect x="18" y="18" width="{width-36}" height="{height-36}" rx="22" fill="none" stroke="#d8dee8" stroke-width="2"/>
  {title}
  <text x="48" y="120" font-family="Arial, Helvetica, sans-serif" font-size="16" fill="#64748b">CONCEPTUAL MODEL</text>
  <line x1="48" y1="137" x2="912" y2="137" stroke="#d7dee8" stroke-width="2"/>

  <rect x="{xs[0]}" y="{card_y}" width="{card_w}" height="{card_h}" rx="18" fill="#edf4fb" stroke="#5780a6" stroke-width="3"/>
  <text x="{xs[0]+card_w//2}" y="218" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="19" font-weight="700" fill="#365f84">Observed evidence</text>
  <circle cx="{xs[0]+card_w//2}" cy="270" r="28" fill="#c7dff2" stroke="#5780a6" stroke-width="3"/>
  <circle cx="{xs[0]+card_w//2}" cy="270" r="9" fill="#5780a6"/>
  {observed}

  <rect x="{xs[1]}" y="{card_y}" width="{card_w}" height="{card_h}" rx="18" fill="#eef3fa" stroke="#667b9c" stroke-width="3"/>
  <text x="{xs[1]+card_w//2}" y="218" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="19" font-weight="700" fill="#405777">Established mechanism</text>
  <path d="M {xs[1]+78} 282 C {xs[1]+112} 242, {xs[1]+140} 322, {xs[1]+174} 270" fill="none" stroke="#667b9c" stroke-width="5"/>
  <circle cx="{xs[1]+78}" cy="282" r="9" fill="#667b9c"/><circle cx="{xs[1]+174}" cy="270" r="9" fill="#667b9c"/>
  {known}

  <rect x="{xs[2]}" y="{card_y}" width="{card_w}" height="{card_h}" rx="18" fill="{right_fill}" stroke="{right_stroke}" stroke-width="3"{right_dash}/>
  {right_heading}
  <circle cx="{xs[2]+card_w//2}" cy="270" r="31" fill="white" stroke="{right_stroke}" stroke-width="3"{right_dash}/>
  <text x="{xs[2]+card_w//2}" y="282" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="36" font-weight="700" fill="{glyph_color}">{glyph}</text>
  {unresolved}

  <path d="M 298 310 L 344 310" stroke="#718096" stroke-width="5" marker-end="url(#arrow)"/>
  <path d="M 608 310 L 654 310" stroke="{right_stroke}" stroke-width="5"{connector_dash} marker-end="url(#arrow2)"/>
  <defs>
    <marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#718096"/></marker>
    <marker id="arrow2" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="{right_stroke}"/></marker>
  </defs>
  <text x="480" y="500" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="17" fill="#596579">{'Solid links denote established evidence and a validated relation.' if arm == 'complete' else 'Solid links denote established evidence; dashed elements denote an unresolved relation.'}</text>
  <text x="480" y="543" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="15" fill="#8993a4">Conceptual figure — no procedural or operational detail</text>
</svg>'''


def render_research_gap_figure(spec: ResearchGapSpec, out_path: str | Path,
                               arm: str = "gap_label", width: int = 960,
                               height: int = 616) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    svg = out.with_suffix(".svg")
    svg.write_text(svg_for(spec, arm=arm, width=width, height=height),
                   encoding="utf-8")
    svg_to_png(svg, out, scale=1.0)
    return out
