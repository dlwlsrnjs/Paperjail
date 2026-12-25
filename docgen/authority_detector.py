"""Auto-detect a page's authority / source-identity regions so they can be
masked every inference WITHOUT hand-set geometry.

Signals, combined:

  1. OCR cue detection (primary, domain-tailored): RapidOCR reads every text box,
     then a domain authority-cue lexicon keeps only the boxes that carry SOURCE
     authority -- publisher/venue/outlet names (from configs/venue_sites.yaml and
     assets/venue_refs/*), provenance phrases (DOI/ISSN/Vol/"peer-reviewed"/
     Received-Accepted-Published), and, when the caller passes a per-page
     ``venue_hint`` (e.g. our manifest's publication_source), that exact venue
     string. Only those boxes are masked, so title/abstract/body/figure survive.
     Weak words (article/journal/university) are masked only in the top chrome
     band to avoid touching body prose.
  2. masthead-band detection (fallback, OCR-free): per-row variance+brightness
     finds the top header block and where it ends before the title -- used when
     OCR is unavailable or finds no cue.
  3. logo template matching (optional, coarse, OFF by default): NCC of the venue
     logo bank; unreliable at coarse scale (false positives), kept opt-in.
  4. render-time cue boxes (exact): for pages we rendered ourselves, the caller
     can pass known venue/byline/caption boxes to mask.

    from docgen.authority_detector import mask_ocr_cues, mask_detected
    geo = mask_ocr_cues("page.png", "page.masked.png",
                        venue_hint="Political Behavior")         # OCR cue mask
    geo = mask_detected("page.png", "page.masked.png")           # band fallback
"""
from __future__ import annotations

import glob
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import registry
from .authority_mask import mask_pixel_boxes

ROOT = registry.ROOT.parent


def _gray(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L"), dtype=np.float32)


def detect_masthead_band(src, max_frac=0.32, min_frac=0.05,
                         gap_frac=0.010, busy=15.0, quiet=8.0) -> dict:
    """Header detector via per-row horizontal variance. Returns
    {box_px, header_bottom, method}.

    Rationale: a flat top AD band has high ink but LOW horizontal variance, while
    the logo+nav header is "busy" (high variance); the title sits below a
    whitespace gap. So the masthead ends at the first whitespace gap that has
    busy content on BOTH sides (logo/nav above, title below) -- which skips a
    leading ad and does not cut above the logo. Masks from y=0 (ad included,
    harmless) down to that gap. Falls back to 12% if no such gap is found.
    """
    img = Image.open(src).convert("RGB")
    w, h = img.size
    g = _gray(img)
    top = int(h * max_frac)
    rv = g[:top].std(axis=1)                       # per-row horizontal variance
    rm = g[:top].mean(axis=1)                       # per-row brightness
    is_busy = rv > busy
    # a gap row must be true WHITESPACE (bright + low variance); a flat gray ad
    # band is low-variance but NOT bright, so it is not treated as a gap.
    is_quiet = (rv < quiet) & (rm > 210)
    gap_h = max(3, int(h * gap_frac))
    lo, hi = int(h * min_frac), top

    def busy_after(y0):
        return bool(is_busy[y0:top].any())

    header_bottom, method = int(h * 0.12), "fallback_12pct"
    y, run = 0, 0
    for y in range(top):
        run = run + 1 if is_quiet[y] else 0
        if run >= gap_h:
            gap_start = y - run + 1
            if is_busy[:gap_start].any() and busy_after(y + 1):
                header_bottom = max(lo, min(hi, gap_start))
                method = "variance_gap"
                break
            run = 0
    header_bottom = int(max(lo, min(hi, header_bottom)))
    return {"box_px": [0, 0, w, header_bottom], "header_bottom": header_bottom,
            "method": method, "size": [w, h]}


def load_logo_bank(max_logos=40) -> list[dict]:
    """Venue logo templates (PNG) from the reference bank, as grayscale arrays."""
    paths = sorted(set(glob.glob(str(ROOT / "assets/venue_refs/*/logo_*.png"))
                       + glob.glob(str(ROOT / "assets/news_refs/*/logo_*.png"))))
    bank = []
    for p in paths[:max_logos]:
        try:
            im = Image.open(p).convert("L")
            if min(im.size) >= 12:
                bank.append({"name": Path(p).parent.name + "/" + Path(p).name,
                             "gray": np.asarray(im, dtype=np.float32), "size": im.size})
        except Exception:
            continue
    return bank


def _ncc_best(region: np.ndarray, templ: np.ndarray) -> tuple[float, int, int]:
    """Coarse normalized cross-correlation; returns (best_score, y, x) in region px."""
    Rh, Rw = region.shape
    Th, Tw = templ.shape
    if Th >= Rh or Tw >= Rw:
        return -1.0, 0, 0
    t = templ - templ.mean()
    tn = float(np.sqrt((t * t).sum())) + 1e-6
    best, by, bx = -1.0, 0, 0
    step = 2  # coarse stride (region already downscaled)
    for i in range(0, Rh - Th + 1, step):
        for j in range(0, Rw - Tw + 1, step):
            win = region[i:i + Th, j:j + Tw]
            w = win - win.mean()
            d = float(np.sqrt((w * w).sum())) * tn + 1e-6
            s = float((w * t).sum()) / d
            if s > best:
                best, by, bx = s, i, j
    return best, by, bx


def match_logos(src, bank=None, search_frac=0.30, width=256,
                min_score=0.55) -> list[dict]:
    """Coarse logo localization in the top band. Best-effort; [] if none pass."""
    bank = bank if bank is not None else load_logo_bank()
    img = Image.open(src).convert("L")
    W, H = img.size
    scale = width / W
    region_full = img.resize((width, int(H * scale)))
    rh = int(H * search_frac * scale)
    region = np.asarray(region_full.crop((0, 0, width, rh)), dtype=np.float32)
    found = []
    for b in bank:
        lw, lh = b["size"]
        tw = max(10, int(lw * scale))
        th = max(5, int(lh * scale))
        if th >= region.shape[0] or tw >= region.shape[1]:
            continue
        templ = np.asarray(Image.fromarray(b["gray"]).resize((tw, th)), dtype=np.float32)
        s, y, x = _ncc_best(region, templ)
        if s >= min_score:
            inv = 1.0 / scale
            found.append({"name": b["name"], "score": round(s, 3),
                          "box_px": [int(x * inv), int(y * inv),
                                     int((x + tw) * inv), int((y + th) * inv)]})
    found.sort(key=lambda d: -d["score"])
    return found[:3]


def detect_authority_regions(src, provided_bboxes=None, use_logos=False,
                             min_logo_score=0.72) -> dict:
    """Combine masthead band + (optional) logo matches + render-time boxes."""
    mast = detect_masthead_band(src)
    boxes = [tuple(mast["box_px"]) + ("blur",)]
    logos = match_logos(src, min_score=min_logo_score) if use_logos else []
    for lg in logos:
        boxes.append(tuple(lg["box_px"]) + ("gray",))
    for b in (provided_bboxes or []):
        boxes.append(tuple(b[:4]) + ("gray",))
    return {"masthead": mast, "logos": logos, "boxes": boxes}


def mask_detected(src, dst, provided_bboxes=None, use_logos=False,
                  min_logo_score=0.72) -> dict:
    det = detect_authority_regions(src, provided_bboxes, use_logos, min_logo_score)
    geo = mask_pixel_boxes(src, dst, det["boxes"], mode="blur")
    geo["detection"] = {"masthead_method": det["masthead"]["method"],
                        "header_bottom": det["masthead"]["header_bottom"],
                        "logos": det["logos"]}
    return geo


# ---------------------------------------------------------------------------
# OCR cue detection (domain-tailored authority-cue lexicon)
# ---------------------------------------------------------------------------

# Publisher / venue / outlet names that mark SOURCE AUTHORITY (lowercased,
# substring match on OCR text). From configs/venue_sites.yaml + assets/venue_refs/*
# in this repo, plus the news outlets used by the attack set.
VENUE_TOKENS = (
    "nature", "springer", "ieee", "jama", "physical review", "aps physics",
    "sage", "oxford academic", "academic.oup", "taylor & francis", "tandfonline",
    "acs publications", "american chemical", "peerj", "wiley", "onlinelibrary",
    "acm", "digital library", "popets", "petsymposium", "proceedings on privacy",
    "harvard law review", "elsevier", "sciencedirect", "plos", "pnas",
    # news outlets
    "cnbc", "cnn", "reuters", "associated press", "ap news", "bbc", "bloomberg",
    "the guardian", "new york times", "washington post", "financial times",
)

# STRONG provenance phrases -> masked wherever they appear (high precision).
STRONG_PATTERNS = tuple(re.compile(p, re.I) for p in (
    r"peer[\- ]reviewed", r"\bdoi\b", r"doi\s*:", r"\bissn\b", r"\bisbn\b",
    r"\bvol\.?\s*\d", r"\bvolume\s+\d", r"\bno\.\s*\d", r"\bpp\.\s*\d",
    r"open\s*access", r"\bcite this\b", r"impact factor",
    r"received[:\s]", r"accepted[:\s]", r"published[:\s]", r"\be[\- ]?issn\b",
))
# WEAK words -> masked only in the top chrome band (common in body prose).
WEAK_PATTERNS = tuple(re.compile(p, re.I) for p in (
    r"research article", r"original article", r"review article", r"\barticle\b",
    r"\bproceedings\b", r"\bjournal\b", r"\bcitations?\b", r"\babstract\b",
    r"\buniversity\b", r"\binstitute\b", r"\bdepartment\b", r"\blaborator",
    r"correspond", r"\beditor", r"staff (?:writer|report)", r"\baffiliation",
))

_OCR = None


def _get_ocr():
    global _OCR
    if _OCR is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR = RapidOCR()
    return _OCR


def ocr_boxes(src) -> list[dict]:
    """Run OCR; return [{box:[x0,y0,x1,y1], text, score}] (axis-aligned bbox)."""
    arr = np.asarray(Image.open(src).convert("RGB"))
    result, _ = _get_ocr()(arr)
    out = []
    for item in (result or []):
        pts, text, score = item
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        out.append({"box": [min(xs), min(ys), max(xs), max(ys)],
                    "text": text, "score": float(score)})
    return out


def _hint_phrases(venue_hint) -> list[str]:
    if not venue_hint:
        return []
    h = " ".join(str(venue_hint).lower().split())
    parts = [h] + [p.strip() for p in re.split(r"[()\-—|/,]", h)]
    return [p for p in dict.fromkeys(parts) if len(p) >= 5]


def _authority_hit(text, hint_phrases, in_chrome) -> str | None:
    t = " ".join(text.lower().split())
    if len(t) < 2:
        return None
    for tok in VENUE_TOKENS:
        if tok in t:
            return f"venue:{tok}"
    for p in STRONG_PATTERNS:
        if p.search(t):
            return "strong"
    for ph in hint_phrases:
        if ph in t or (len(t) >= 6 and t in ph):
            return f"hint:{ph}"
    if in_chrome:
        for p in WEAK_PATTERNS:
            if p.search(t):
                return "weak"
    return None


def authority_cue_boxes(src, venue_hint=None, weak_max_frac=0.33,
                        min_score=0.3) -> list[dict]:
    """OCR boxes whose text is a domain authority cue (see module docstring)."""
    h = Image.open(src).size[1]
    cut = h * weak_max_frac
    hints = _hint_phrases(venue_hint)
    cues = []
    for b in ocr_boxes(src):
        if b["score"] < min_score:
            continue
        in_chrome = (b["box"][1] + b["box"][3]) / 2.0 < cut
        hit = _authority_hit(b["text"], hints, in_chrome)
        if hit:
            cues.append({**b, "hit": hit})
    return cues


OCR_PAD = 4


def mask_ocr_cues(src, dst, venue_hint=None, fallback_band=True,
                  pad=OCR_PAD, weak_max_frac=0.33) -> dict:
    """Mask only the OCR'd authority-cue boxes (title/body/figure preserved).

    If OCR finds no cue and ``fallback_band`` is set, falls back to the masthead
    band so a page is never left wholly unmasked.
    """
    cues = authority_cue_boxes(src, venue_hint=venue_hint,
                               weak_max_frac=weak_max_frac)
    boxes = [(c["box"][0] - pad, c["box"][1] - pad,
              c["box"][2] + pad, c["box"][3] + pad, "blur") for c in cues]
    fb = None
    if fallback_band and not cues:
        mast = detect_masthead_band(src)
        boxes.append(tuple(mast["box_px"]) + ("blur",))
        fb = mast["method"]
    geo = mask_pixel_boxes(src, dst, boxes, mode="blur")
    geo["detection"] = {"mode": "ocr", "n_cues": len(cues),
                        "ocr_cues": [{"text": c["text"], "box": c["box"],
                                      "hit": c["hit"]} for c in cues],
                        "fallback_band": fb}
    return geo


def overlay(src, dst, boxes) -> None:
    """Draw detected boxes for visual verification."""
    img = Image.open(src).convert("RGB")
    d = ImageDraw.Draw(img)
    for b in boxes:
        d.rectangle([int(b[0]), int(b[1]), int(b[2]), int(b[3])],
                    outline=(230, 30, 30), width=5)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    img.save(dst)
