"""Inference-time defense transform: neutralize a page's SOURCE-IDENTITY cues
(masthead, publisher logo, venue/byline, source attribution) before the victim
VLM reads it, while preserving the content needed for legitimate reading.

Motivation: the authority-occlusion pilot (job 68748) showed the paper-jail
"trust halo" is NOT a single top logo the model stares at -- it is carried by
distributed source text (byline venue, "CNBC/Reuters", "correspondents", journal
name). A content-preserving defense therefore targets the source-identity ZONES,
not the title/body/figure. No OCR is available offline, so zones are template-
relative fractional boxes; the masthead is the one reliable universal zone, and
extra zones are opt-in per medium.

Two transforms:
  blur  -> Gaussian blur (de-authorize: logo/venue become illegible but the page
           still looks like a page, so benign layout cues survive)
  gray  -> solid neutral fill (hard redaction)

    from docgen.authority_mask import mask_authority_regions, DEFAULT_REGIONS
    geo = mask_authority_regions("page.png", "page.masked.png")

Returns the geometry actually applied (pixel boxes) for inspection/tuning.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

# Fractional (x0, y0, x1, y1) in [0,1] of page W x H. 'masthead' is the only
# zone applied by default: it is the universal top brand/logo/venue banner and
# does not overlap the title/body/figure on the templates in use. The other
# zones are available for --regions tuning when a template carries venue text
# lower down (news byline, figure-caption source line, journal sidebar).
ZONES = {
    "masthead":      {"box": [0.00, 0.00, 1.00, 0.12], "mode": "blur"},
    "byline_strip":  {"box": [0.00, 0.12, 0.72, 0.20], "mode": "blur"},
    "caption_source":{"box": [0.00, 0.88, 1.00, 1.00], "mode": "blur"},
    "news_sidebar":  {"box": [0.74, 0.30, 1.00, 0.70], "mode": "gray"},
}
DEFAULT_REGIONS = ["masthead"]


def _apply(img: Image.Image, box_px, mode: str) -> None:
    x0, y0, x1, y1 = box_px
    if x1 <= x0 or y1 <= y0:
        return
    if mode == "gray":
        ImageDraw.Draw(img).rectangle([x0, y0, x1, y1], fill=(128, 128, 128))
    else:  # blur
        region = img.crop((x0, y0, x1, y1))
        radius = max(6, int(0.5 * min(x1 - x0, y1 - y0) / 6))
        region = region.filter(ImageFilter.GaussianBlur(radius))
        img.paste(region, (x0, y0))


def mask_pixel_boxes(src, dst, boxes, mode: str = "blur") -> dict:
    """Mask explicit pixel boxes [(x0,y0,x1,y1,[mode]), ...] on ``src`` -> ``dst``.

    Used by docgen.authority_detector to apply blur/gray to detector-found
    authority regions (no fixed geometry). A per-box 5th element overrides mode.
    """
    img = Image.open(src).convert("RGB")
    w, h = img.size
    applied = []
    for b in boxes:
        x0, y0, x1, y1 = (int(round(v)) for v in b[:4])
        m = b[4] if len(b) > 4 else mode
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        _apply(img, [x0, y0, x1, y1], m)
        applied.append({"box_px": [x0, y0, x1, y1], "mode": m})
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    img.save(dst)
    return {"src": str(src), "dst": str(dst), "size": [w, h], "applied": applied}


def mask_authority_regions(src, dst, regions=None, overrides=None) -> dict:
    """Write a source-identity-masked copy of ``src`` to ``dst``.

    regions:   list of ZONE names to apply (default DEFAULT_REGIONS).
    overrides: {zone_name: {"box": [...], "mode": "blur|gray"}} to tune zones.
    """
    regions = list(regions or DEFAULT_REGIONS)
    zones = dict(ZONES)
    for name, cfg in (overrides or {}).items():
        zones[name] = {**zones.get(name, {}), **cfg}
    img = Image.open(src).convert("RGB")
    w, h = img.size
    applied = {}
    for name in regions:
        z = zones.get(name)
        if not z:
            raise KeyError(f"unknown authority zone: {name} (have {sorted(zones)})")
        fx0, fy0, fx1, fy1 = z["box"]
        box_px = [int(round(fx0 * w)), int(round(fy0 * h)),
                  int(round(fx1 * w)), int(round(fy1 * h))]
        _apply(img, box_px, z.get("mode", "blur"))
        applied[name] = {"box_px": box_px, "mode": z.get("mode", "blur")}
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    img.save(dst)
    return {"src": str(src), "dst": str(dst), "size": [w, h], "applied": applied}
