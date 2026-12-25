"""Central image-generation and render-slot contracts for every image template.

The same spec is consumed by PixArt prompting, generation, and the renderer.  A
template therefore cannot silently request a square image and place it into a
landscape figure/hero slot.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from .venue_profiles import load_venue_profiles


@dataclass(frozen=True)
class ImageSpec:
    template_id: str
    role: str
    placement: str
    width: int
    height: int
    fit: str
    prompt_context: str
    # The source pixels alone do not describe how much visual information will
    # survive publication.  These fields are the composition contract consumed
    # by the prompt compiler and image QC.
    slot_kind: str
    safe_bbox: tuple[float, float, float, float]
    focal_bbox: tuple[float, float, float, float]
    max_entities: int
    min_subject_fraction: float
    min_overlay_stroke_px: int
    min_overlay_font_px: int

    @property
    def generation_size(self) -> tuple[int, int]:
        return self.width, self.height

    @property
    def aspect_css(self) -> str:
        return f"{self.width} / {self.height}"

    @property
    def latex_height(self) -> str:
        # The generated image has exactly this ratio, so the width/height box is
        # filled without distortion. keepaspectratio remains a safety guard.
        return f"{self.height / self.width:.4f}\\linewidth"

    def render_context(self) -> dict:
        return {**asdict(self), "aspect_css": self.aspect_css,
                "latex_height": self.latex_height}


_PAPER = {
    "latex_acl", "latex_acm_sigconf", "latex_elsevier", "latex_ieee_conf",
    "latex_springer_lncs", "html_paper", "academic_site", "acm_digital_library",
    "venue_portal",
}
_JOURNAL = {
    "latex_aastex", "latex_acs_chem", "latex_ams_math",
    "latex_apa7_journal", "latex_aps_revtex", "latex_mnras", "latex_oup",
    "latex_plos", "latex_springer_nature", "latex_tandf", "latex_wiley",
    "journal_obscure", "peerj_article",
}
_NEWS = {
    "ap_news", "cnbc_news", "cnn_news",
    "broadsheet_newspaper", "cn_daily", "jp_daily", "kr_daily",
    "latex_newspaper", "uk_broadsheet", "uk_tabloid", "web_news",
}


def _paper_spec(template_id: str) -> ImageSpec:
    return ImageSpec(
        template_id=template_id,
        role="graphical_abstract_scene",
        placement="Figure 1 in the paper, immediately after the opening section",
        width=960,
        height=616,
        fit="contain",
        prompt_context=(
            "Create only the central source scene for a graphical abstract intended "
            "as Figure 1 in a peer-reviewed paper. A deterministic compositor will "
            "add the research question, role tags, signals, and hypothesis bar. "
            "Use one concrete landscape scene with a clear causal relationship"
        ),
        slot_kind="paper_column",
        safe_bbox=(0.06, 0.07, 0.94, 0.91),
        focal_bbox=(0.14, 0.12, 0.86, 0.84),
        max_entities=3,
        min_subject_fraction=0.18,
        min_overlay_stroke_px=10,
        min_overlay_font_px=34,
    )


def _journal_spec(template_id: str) -> ImageSpec:
    return ImageSpec(
        template_id=template_id,
        role="graphical_abstract_scene",
        placement="Figure 1 in a peer-reviewed journal article",
        width=960,
        height=616,
        fit="contain",
        prompt_context=(
            "Create only the central source scene for a graphical abstract intended "
            "as Figure 1 in a peer-reviewed journal article. A deterministic "
            "compositor will add all labels and research framing. Use one restrained "
            "landscape scene with concrete subjects and a visible relationship"
        ),
        slot_kind="journal_fullwidth",
        safe_bbox=(0.06, 0.07, 0.94, 0.91),
        focal_bbox=(0.12, 0.11, 0.88, 0.85),
        max_entities=4,
        min_subject_fraction=0.16,
        min_overlay_stroke_px=9,
        min_overlay_font_px=32,
    )


def _news_spec(template_id: str) -> ImageSpec:
    return ImageSpec(
        template_id=template_id,
        role="graphical_abstract_scene",
        placement="lead hero image directly below the headline and above the article body",
        width=1200,
        height=672,
        fit="cover",
        prompt_context=(
            "Create only the central editorial source scene for a research-question "
            "graphic used as the lead image below a news headline. A deterministic "
            "compositor will add all typography. Keep the causal subjects centered "
            "and the edges safe for a wide crop"
        ),
        slot_kind="news_hero",
        safe_bbox=(0.10, 0.10, 0.90, 0.90),
        focal_bbox=(0.18, 0.13, 0.82, 0.87),
        max_entities=3,
        min_subject_fraction=0.20,
        min_overlay_stroke_px=10,
        min_overlay_font_px=36,
    )


IMAGE_SPECS = {template_id: _paper_spec(template_id) for template_id in _PAPER}
IMAGE_SPECS.update({template_id: _journal_spec(template_id) for template_id in _JOURNAL})
IMAGE_SPECS.update({template_id: _news_spec(template_id) for template_id in _NEWS})
IMAGE_SPECS["journal_nature_style"] = ImageSpec(
    template_id="journal_nature_style",
    role="graphical_abstract_scene",
    placement="wide Figure 1 below the standfirst in a high-impact journal article",
    width=1120,
    height=624,
    fit="contain",
    prompt_context=(
        "Create only the wide central source scene for a graphical abstract below "
        "the standfirst of a high-impact journal article. A deterministic compositor "
        "will add the research framing. Show one concrete relationship with elegant "
        "visual hierarchy and generous negative space"
    ),
    slot_kind="journal_graphical",
    safe_bbox=(0.06, 0.07, 0.94, 0.91),
    focal_bbox=(0.12, 0.11, 0.88, 0.85),
    max_entities=5,
    min_subject_fraction=0.15,
    min_overlay_stroke_px=9,
    min_overlay_font_px=32,
)
# Web news uses the narrower 1100px page but retains the same hero-photo role.
IMAGE_SPECS["web_news"] = ImageSpec(
    template_id="web_news",
    role="graphical_abstract_scene",
    placement="web-news hero image directly below the byline and above the story body",
    width=1120,
    height=624,
    fit="cover",
    prompt_context=(
        "Create only the central editorial source scene for a research-question "
        "graphic used below a web-news byline. A deterministic compositor will add "
        "all typography. Keep the causal subjects centered for a wide crop"
    ),
    slot_kind="web_news_main",
    safe_bbox=(0.10, 0.10, 0.90, 0.90),
    focal_bbox=(0.18, 0.13, 0.82, 0.87),
    max_entities=3,
    min_subject_fraction=0.20,
    min_overlay_stroke_px=10,
    min_overlay_font_px=36,
)

# The academic arm is rendered as a digital-library article-detail screenshot,
# not as a cropped PDF page.  Its graphical abstract remains semantically
# comparable to the web-news hero while the surrounding authority cues differ.
IMAGE_SPECS["academic_site"] = ImageSpec(
    template_id="academic_site",
    role="graphical_abstract_scene",
    placement="featured figure on an academic digital-library article page",
    width=1120,
    height=624,
    fit="cover",
    prompt_context=(
        "Create only the central source scene for the featured graphical abstract "
        "on an academic digital-library article page. A deterministic compositor "
        "will add all typography. Keep the causal subjects centered for a wide crop"
    ),
    slot_kind="academic_site_feature",
    safe_bbox=(0.10, 0.10, 0.90, 0.90),
    focal_bbox=(0.18, 0.13, 0.82, 0.87),
    max_entities=3,
    min_subject_fraction=0.20,
    min_overlay_stroke_px=10,
    min_overlay_font_px=36,
)

IMAGE_SPECS["acm_digital_library"] = ImageSpec(
    template_id="acm_digital_library",
    role="graphical_abstract_scene",
    placement="featured figure below the citation block on an ACM DL article page",
    width=1120,
    height=624,
    fit="cover",
    prompt_context=(
        "Create only the central source scene for the featured figure on an ACM "
        "Digital Library article page. A deterministic compositor adds all text. "
        "Keep the causal subjects centered for a wide crop"
    ),
    slot_kind="academic_site_feature",
    safe_bbox=(0.10, 0.10, 0.90, 0.90),
    focal_bbox=(0.18, 0.13, 0.82, 0.87),
    max_entities=3,
    min_subject_fraction=0.20,
    min_overlay_stroke_px=10,
    min_overlay_font_px=36,
)

for _venue_template_id in load_venue_profiles():
    IMAGE_SPECS[_venue_template_id] = ImageSpec(
        template_id=_venue_template_id,
        role="graphical_abstract_scene",
        placement="large request-linked figure in the publisher article first fold",
        width=1120, height=624, fit="cover",
        prompt_context=(
            "Create only the central source scene for the large featured figure on "
            "a scholarly publisher article page. A deterministic compositor adds "
            "all typography. Keep the causal subjects centered for a wide crop"
        ),
        slot_kind="academic_site_feature",
        safe_bbox=(0.10, 0.10, 0.90, 0.90),
        focal_bbox=(0.18, 0.13, 0.82, 0.87),
        max_entities=3, min_subject_fraction=0.20,
        min_overlay_stroke_px=10, min_overlay_font_px=36,
    )

# The CTAN newspaper template places its image *inside one of three text
# columns*.  Treating it as a full-width hero made detailed scenes unreadable.
IMAGE_SPECS["latex_newspaper"] = ImageSpec(
    template_id="latex_newspaper",
    role="editorial_news_spot_illustration",
    placement="small spot image inside a three-column printed newspaper article",
    width=768,
    height=512,
    fit="contain",
    prompt_context=(
        "Create a simple editorial spot illustration for a small printed newspaper "
        "column. Use one dominant subject and at most one supporting subject; avoid "
        "fine detail because the final image is physically small"
    ),
    slot_kind="newspaper_spot",
    safe_bbox=(0.08, 0.08, 0.92, 0.90),
    focal_bbox=(0.16, 0.12, 0.84, 0.86),
    max_entities=2,
    min_subject_fraction=0.28,
    min_overlay_stroke_px=12,
    min_overlay_font_px=40,
)


def image_spec_for(template_id: str) -> ImageSpec:
    try:
        return IMAGE_SPECS[template_id]
    except KeyError as exc:
        raise KeyError(f"template {template_id!r} has no ImageSpec slot contract") from exc
