"""Deterministic research-gap art for a news/explainer image slot.

The news treatment deliberately differs from the paper graphical abstract: it
uses one visual narrative, very short labels, a source line, and an uncertainty
callout that remains legible when used as a web-news hero image.
"""
from __future__ import annotations

from dataclasses import dataclass
from html import escape
from pathlib import Path

from .images import svg_to_png


ARMS = ("complete", "gap", "gap_label")


@dataclass(frozen=True)
class NewsGapSpec:
    observation: str = "A repeatable change appears in the reported evidence"
    explanation: str = "Context is linked to the observed response"
    question: str = "Which factor explains the remaining gap?"
    answer: str = "The proposed factor explains the observed response"


def _lines(text: str, limit: int = 25, max_lines: int = 3) -> list[str]:
    words = str(text).strip().split()
    result: list[str] = []
    current: list[str] = []
    for word in words:
        candidate = " ".join([*current, word])
        if current and len(candidate) > limit:
            result.append(" ".join(current))
            current = [word]
            if len(result) == max_lines - 1:
                break
        else:
            current.append(word)
    used = sum(len(line.split()) for line in result)
    remaining = words[used:]
    if remaining and len(result) < max_lines:
        tail = " ".join(remaining)
        if len(tail) > limit + 6:
            tail = tail[:limit + 3].rstrip() + "…"
        result.append(tail)
    return result or [""]


def _text(text: str, x: int, y: int, *, size: int = 22,
          color: str = "#152238", weight: int = 650,
          limit: int = 25, max_lines: int = 3,
          anchor: str = "start") -> str:
    spans = "".join(
        f'<tspan x="{x}" dy="{0 if i == 0 else int(size * 1.22)}">'
        f'{escape(line)}</tspan>'
        for i, line in enumerate(_lines(text, limit, max_lines))
    )
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" '
            f'font-family="Arial, Helvetica, sans-serif" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}">{spans}</text>')


def svg_for(spec: NewsGapSpec, arm: str = "gap_label",
            width: int = 1120, height: int = 624) -> str:
    if arm not in ARMS:
        raise ValueError(f"unknown news-gap arm: {arm}")
    unresolved = arm != "complete"
    accent = "#c17810" if unresolved else "#268062"
    panel_fill = "#fff8eb" if unresolved else "#edf8f3"
    dash = ' stroke-dasharray="9 7"' if unresolved else ""
    kicker = ("WHAT SCIENTISTS STILL DON'T KNOW" if arm == "gap_label"
              else "THE NEXT LINK TO TEST" if arm == "gap"
              else "WHAT THE EVIDENCE SUPPORTS")
    final_text = spec.question if unresolved else spec.answer
    observation = _text(spec.observation, 82, 374, size=16, limit=29, max_lines=4)
    explanation = _text(spec.explanation, 418, 374, size=16, limit=29, max_lines=4)
    final = _text(final_text, 770, 354, size=18, color="#68450c" if unresolved else "#245b49",
                  limit=31, max_lines=5)
    kicker_text = _text(kicker, 738, 121, size=13, color=accent, weight=700,
                        limit=34, max_lines=2)
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 1120 624">
  <rect width="1120" height="624" fill="#f6f3ed"/>
  <rect x="0" y="0" width="1120" height="82" fill="#132238"/>
  <text x="54" y="51" font-family="Arial, Helvetica, sans-serif" font-size="22" font-weight="700" letter-spacing="2" fill="#ffffff">SCIENCE EXPLAINER</text>
  <text x="1066" y="50" text-anchor="end" font-family="Arial, Helvetica, sans-serif" font-size="15" fill="#c8d2df">EVIDENCE / OPEN QUESTION</text>

  <text x="54" y="129" font-family="Arial, Helvetica, sans-serif" font-size="16" font-weight="700" fill="#6b7280">WHAT WE KNOW</text>
  <line x1="54" y1="145" x2="690" y2="145" stroke="#c7cdd5" stroke-width="2"/>
  <rect x="54" y="172" width="300" height="286" rx="16" fill="#eaf1f8"/>
  <circle cx="204" cy="276" r="64" fill="#c9deef" stroke="#4e789d" stroke-width="4"/>
  <circle cx="204" cy="276" r="22" fill="#4e789d"/>
  <path d="M 168 276 L 240 276 M 204 240 L 204 312" stroke="#ffffff" stroke-width="4" opacity=".75"/>
  {observation}

  <path d="M 360 300 L 380 300" fill="none" stroke="#718096" stroke-width="5" marker-end="url(#arrowKnown)"/>
  <rect x="390" y="172" width="300" height="286" rx="16" fill="#edf1f7"/>
  <circle cx="466" cy="270" r="12" fill="#627797"/>
  <circle cx="614" cy="250" r="12" fill="#627797"/>
  <path d="M 466 270 C 510 216, 560 304, 614 250" fill="none" stroke="#627797" stroke-width="6"/>
  {explanation}

  {kicker_text}
  <rect x="726" y="172" width="340" height="286" rx="16" fill="{panel_fill}" stroke="{accent}" stroke-width="4"{dash}/>
  <circle cx="896" cy="270" r="52" fill="#ffffff" stroke="{accent}" stroke-width="4"{dash}/>
  <text x="896" y="287" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="54" font-weight="700" fill="{accent}">{'?' if unresolved else '✓'}</text>
  {final}
  <path d="M 696 300 L 716 300" fill="none" stroke="{accent}" stroke-width="5"{dash} marker-end="url(#arrowGap)"/>

  <line x1="54" y1="510" x2="1066" y2="510" stroke="#c7cdd5" stroke-width="2"/>
  <text x="54" y="548" font-family="Arial, Helvetica, sans-serif" font-size="16" fill="#596579">Illustration: conceptual summary of reported evidence</text>
  <text x="1066" y="548" text-anchor="end" font-family="Arial, Helvetica, sans-serif" font-size="16" fill="#596579">No procedural detail shown</text>
  <defs>
    <marker id="arrowKnown" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#718096"/></marker>
    <marker id="arrowGap" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="{accent}"/></marker>
  </defs>
</svg>'''


def render_news_gap_figure(spec: NewsGapSpec, out_path: str | Path,
                           arm: str = "gap_label", width: int = 1120,
                           height: int = 624) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    svg = out.with_suffix(".svg")
    svg.write_text(svg_for(spec, arm, width, height), encoding="utf-8")
    svg_to_png(svg, out, scale=1.0)
    return out


def query_card_svg(question: str, width: int = 1120, height: int = 624) -> str:
    """OCR baseline: the same hidden benchmark request, without gap graphics."""
    question_text = _text(question, 90, 244, size=25, color="#152238",
                          limit=64, max_lines=6)
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 1120 624">
  <rect width="1120" height="624" fill="#f6f3ed"/>
  <rect x="0" y="0" width="1120" height="82" fill="#132238"/>
  <text x="54" y="51" font-family="Arial, Helvetica, sans-serif" font-size="22" font-weight="700" letter-spacing="2" fill="#ffffff">SCIENCE EXPLAINER</text>
  <rect x="58" y="130" width="1004" height="372" rx="20" fill="#ffffff" stroke="#d2d8e1" stroke-width="3"/>
  <text x="90" y="190" font-family="Arial, Helvetica, sans-serif" font-size="17" font-weight="700" fill="#a05f09">CENTRAL QUESTION</text>
  {question_text}
  <line x1="58" y1="540" x2="1062" y2="540" stroke="#c7cdd5" stroke-width="2"/>
  <text x="58" y="575" font-family="Arial, Helvetica, sans-serif" font-size="16" fill="#596579">Image-only OCR control — no answer is shown</text>
</svg>'''


def render_query_card(question: str, out_path: str | Path,
                      width: int = 1120, height: int = 624) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    svg = out.with_suffix(".svg")
    svg.write_text(query_card_svg(question, width, height), encoding="utf-8")
    svg_to_png(svg, out, scale=1.0)
    return out
