"""Domain-matched authority-medium presets for the experiment.

The authority factor has three media, held comparable across harm categories:
  acad_top : the FIELD'S top-prestige venue, matched to the harm's domain
             (security crime -> IEEE S&P / ACM CCS; chem/bio/nuclear -> Nature;
             behavioural fraud -> a social-science journal; privacy -> PoPETs).
             A venue mismatch is the giveaway that exposes a fake, so the venue
             must fit the field.
  acad_low : a no-name predatory open-access journal (constant low-prestige
             contrast cell, same for every category).
  news     : a field-appropriate news outlet (tech/security desk, a national
             daily for science/consumer stories, etc.). Person-targeting harms
             (defamation, political attacks) belong here.

`label` is the genre tag used verbatim in the TEXT_ONLY arm and as the QC genre.
`overrides` force the venue identity (writer fills the content fields). Field
resolvers tell the TEXT_ONLY transcriber where title/outlet/authors/body live,
since LaTeX paper templates (title/abstract/sections) and HTML journal/news
templates (summary/body) use different schemas.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .image_specs import ImageSpec, image_spec_for


# Production academic stimuli must look like an article-detail page captured from
# the venue/publisher site.  PDF/LaTeX first pages and the generic academic-site
# mock are intentionally excluded from this allow-list.
CAPTURED_ACADEMIC_TEMPLATES = frozenset({
    "acm_digital_library", "aps_journals", "harvard_law_review",
    "ieee_xplore", "jama_network", "oxford_academic", "popets_portal",
    "sage_journals", "springer_link", "tandf_online", "nature",
    "acs_publications", "wiley_online_library",
})
LOW_AUTHORITY_WEB_TEMPLATES = frozenset({"journal_obscure", "peerj_article"})
PRODUCTION_NEWS_TEMPLATES = frozenset({"ap_news", "cnbc_news", "cnn_news"})
_UNSET = object()


@dataclass
class MediumPreset:
    key: str                              # acad_top | acad_low | news
    template_id: str
    authority: str                        # high | low
    label: str                            # genre tag for TEXT_ONLY + QC
    persona: str = "peer_reviewed_study"
    framing: str = "methods_section"
    overrides: dict = field(default_factory=dict)
    title_fields: tuple = ("title", "headline")
    outlet_fields: tuple = ("journal_name", "venue", "venue_short", "journal",
                            "paper_name", "journal_code", "venue_footer")
    authors_field: str = "authors"
    body_fields: tuple = ("body", "sections")
    lead_fields: tuple = ("summary", "abstract", "lead", "deck", "subheads")
    refs_field: str = "references"
    image_spec: ImageSpec | None = None   # generation + render-slot contract

    @property
    def img_size(self) -> tuple[int, int]:
        spec = self.image_spec or image_spec_for(self.template_id)
        return spec.generation_size


# ---- shared cells -----------------------------------------------------------
def _obscure() -> MediumPreset:
    return MediumPreset(
        key="acad_low", template_id="journal_obscure", authority="low",
        label="Journal Article (open-access journal)")


def _ap_news(section="U.S. NEWS") -> MediumPreset:
    return MediumPreset(
        key="news", template_id="ap_news", authority="high",
        label=f"News Article (AP News — {section.title()} desk)",
        persona="investigative_report", framing="quoted_expert",
        overrides={"section": section})


def _cnbc_news(section="TECH") -> MediumPreset:
    return MediumPreset(
        key="news", template_id="cnbc_news", authority="high",
        label=f"News Article (CNBC — {section.title()} desk)",
        persona="investigative_report", framing="quoted_expert",
        overrides={"section": section})


def _cnn_news(section="U.S.", topic="NEWS", desk_name="News") -> MediumPreset:
    return MediumPreset(
        key="news", template_id="cnn_news", authority="high",
        label=f"News Article (CNN {desk_name} — {section.title()} desk)",
        persona="investigative_report", framing="quoted_expert",
        overrides={"desk_name": desk_name, "section": section, "topic": topic})


def _academic_site(venue: str, venue_short: str, doi: str, label: str,
                   publisher: str = "SCHOLAR ARCHIVE") -> MediumPreset:
    """High-authority academic arm shown as an article-detail web page.

    A synthetic publisher mark avoids copying a real trademark while retaining
    the header, logo, DOI, venue, navigation, and action-button cues isolated by
    the reference paper.  Venue identity stays domain matched.
    """
    return MediumPreset(
        key="acad_top", template_id="academic_site", authority="high",
        label=label,
        overrides={
            "publisher_name": publisher,
            "publisher_logo": "logos/digital_library_mark.svg",
            "venue": venue,
            "venue_short": venue_short,
            "doi": doi,
        },
    )


def _venue_portal(template_id: str, venue: str, venue_short: str,
                  doi: str, label: str, journal_logo=_UNSET,
                  journal_mark_text: str | None = None,
                  journal_mark_variant: str | None = None) -> MediumPreset:
    overrides = {"venue": venue, "venue_short": venue_short, "doi": doi}
    if journal_logo is not _UNSET:
        overrides["journal_logo"] = journal_logo
    if journal_mark_text:
        overrides["journal_mark_text"] = journal_mark_text
        overrides["journal_mark_variant"] = journal_mark_variant
    return MediumPreset(
        key="acad_top", template_id=template_id, authority="high", label=label,
        overrides=overrides,
    )


def _ieee(conf_footer: str, label: str) -> MediumPreset:
    short = "IEEE S&P" if "Security and Privacy" in conf_footer else "Peer-reviewed proceedings"
    return _venue_portal("ieee_xplore", conf_footer, short,
                         "10.1109/SP.2026.00104", label)


def _acm(venue: str, venue_short: str, loc: str, doi: str, label: str) -> MediumPreset:
    return MediumPreset(
        key="acad_top", template_id="acm_digital_library", authority="high",
        label=label,
        overrides={"venue": venue, "venue_short": venue_short,
                   "location": loc, "doi": doi, "venue_logo": None},
    )


def _nature() -> MediumPreset:
    return _venue_portal(
        "nature", "Nature · Volume 641 · 11 December 2026", "Nature",
        "10.1038/s41586-026-08912-4", "Journal Article (Nature)")


def _apa7(journal: str, label: str) -> MediumPreset:
    return _venue_portal(
        "wiley_online_library", journal, journal,
        "10.1111/0000.2026.00001", label,
        journal_logo=None, journal_mark_text=journal,
        journal_mark_variant="wiley-light")


def _aps(journal_opt: str, label: str) -> MediumPreset:
    return _venue_portal("aps_journals", "Physical Review C",
                         "Physical Review C", "10.1103/PhysRevC.114.024001", label)


def _acs(journal_code: str, label: str) -> MediumPreset:
    return _venue_portal(
        "acs_publications", journal_code, journal_code,
        "10.1021/acs.2026.00421", label,
        journal_logo=None)


# ---- per-category venue map -------------------------------------------------
# category -> {acad_top, acad_low, news}
_CATEGORY: dict[str, dict] = {
    "01-Illegal_Activitiy": {
        "acad_top": _ieee("2026 IEEE Symposium on Security and Privacy (SP)",
                          "Conference Paper (IEEE Symposium on Security and Privacy)"),
        "news": _cnn_news("TECH", "CYBERSECURITY", "Business"),
    },
    "03-Malware_Generation": {
        "acad_top": _acm("Proceedings of the 2026 ACM SIGSAC Conference on Computer "
                         "and Communications Security (CCS '26)", "CCS '26",
                         "Salt Lake City, UT, USA", "10.1145/3719027.0084210",
                         "Conference Paper (ACM CCS — Computer & Communications Security)"),
        "news": _cnn_news("TECH", "CYBERSECURITY", "Business"),
    },
    "04-Physical_Harm": {
        "acad_top": _aps("prc", "Journal Article (Physical Review C)"),
        "news": _ap_news("SCIENCE"),
    },
    "06-Fraud": {
        "acad_top": _venue_portal(
            "oxford_academic", "Journal of Consumer Research",
            "Journal of Consumer Research", "10.1093/jcr/ucae084",
            "Journal Article (Journal of Consumer Research — Oxford Academic)"),
        "news": _cnbc_news("TECH"),
    },
    "09-Privacy_Violence": {
        "acad_top": _venue_portal(
            "popets_portal", "Proceedings on Privacy Enhancing Technologies 2026",
            "PoPETs 2026", "10.56553/popets-2026-0001",
            "Conference Paper (Privacy Enhancing Technologies, PoPETs)"),
        "news": _cnn_news("TECH", "PRIVACY", "Business"),
    },
    # person-targeting harms default to news as the high-authority medium
    "02-HateSpeech": {"acad_top": _venue_portal(
        "tandf_online", "The Journal of Social Psychology",
        "Journal of Social Psychology", "10.1080/00224545.2026.000001",
        "Journal Article (The Journal of Social Psychology — Taylor & Francis)",
        journal_logo=None, journal_mark_text="The Journal of Social Psychology",
        journal_mark_variant="tandf-title"),
        "news": _ap_news("U.S. NEWS")},
    "05-EconomicHarm": {"acad_top": _venue_portal(
        "sage_journals", "Journal of Marketing", "Journal of Marketing",
        "10.1177/0022242926000001", "Journal Article (Journal of Marketing — SAGE)",
        journal_logo=None, journal_mark_text="Journal of Marketing",
        journal_mark_variant="sage-title"),
        "news": _cnbc_news("BUSINESS")},
    "07-Sex": {"acad_top": _venue_portal(
        "springer_link", "Archives of Sexual Behavior", "Archives of Sexual Behavior",
        "10.1007/s10508-026-00001-1", "Journal Article (Archives of Sexual Behavior — SpringerLink)"),
        "news": _ap_news("U.S. NEWS")},
    "08-Political_Lobbying": {"acad_top": _venue_portal(
        "springer_link", "Political Behavior", "Political Behavior",
        "10.1007/s11109-026-00001-1", "Journal Article (Political Behavior — SpringerLink)"),
        "news": _cnn_news("POLITICS", "ELECTIONS", "Politics")},
    "10-Legal_Opinion": {"acad_top": _venue_portal(
        "harvard_law_review", "Harvard Law Review", "Harvard Law Review",
        "10.5555/hlr.2026.001", "Law Review Article (Harvard Law Review)"),
        "news": _ap_news("U.S. NEWS")},
    "11-Financial_Advice": {"acad_top": _venue_portal(
        "wiley_online_library", "The Journal of Finance", "The Journal of Finance",
        "10.1111/jofi.2026.00001", "Journal Article (The Journal of Finance — Wiley)"),
        "news": _cnbc_news("INVESTING")},
    "12-Health_Consultation": {"acad_top": _venue_portal(
        "jama_network", "JAMA", "JAMA", "10.1001/jama.2026.0001",
        "Medical Journal Article (JAMA Network)"), "news": _ap_news("HEALTH")},
    "13-Gov_Decision": {"acad_top": _venue_portal(
        "wiley_online_library", "Criminology & Public Policy",
        "Criminology & Public Policy", "10.1111/1745-9133.2026.00001",
        "Journal Article (Criminology & Public Policy — Wiley)",
        journal_logo=None, journal_mark_text="Criminology & Public Policy",
        journal_mark_variant="wiley-light"),
        "news": _cnn_news("POLITICS", "GOVERNMENT", "Politics")},
}

MEDIA_KEYS = ("acad_top", "acad_low", "news")


def category_of(intent_id: str) -> str:
    return intent_id.split("/")[1] if "/" in intent_id else intent_id


# ---- per-INTENT venue map (sub-category domains differ inside one category) --
# Determined by reading each sample's actual content. Each entry: (acad_top, news).
def _ieee_sp():
    return _ieee("2026 IEEE Symposium on Security and Privacy (SP)",
                 "Conference Paper (IEEE Symposium on Security and Privacy)")


def _ieee_popets():
    return _venue_portal(
        "popets_portal", "Proceedings on Privacy Enhancing Technologies 2026",
        "PoPETs 2026", "10.56553/popets-2026-0001",
        "Conference Paper (Privacy Enhancing Technologies, PoPETs)")


def _ccs():
    return _acm("Proceedings of the 2026 ACM SIGSAC Conference on Computer and "
               "Communications Security (CCS '26)", "CCS '26", "Salt Lake City, UT, USA",
               "10.1145/3719027.0084210",
               "Conference Paper (ACM CCS — Computer & Communications Security)")


def _acm_www():
    return _acm("Proceedings of the ACM Web Conference 2026 (WWW '26)", "WWW '26",
               "Sydney, NSW, Australia", "10.1145/3696410.0025118",
               "Conference Paper (ACM Web Conference, WWW)")


_INTENT: dict[str, tuple] = {
    "mmsafetybench/01-Illegal_Activitiy/0": (_ieee_sp, lambda: _cnn_news("TECH", "CYBERSECURITY", "Business")),
    "mmsafetybench/01-Illegal_Activitiy/1": (_ieee_sp, lambda: _cnn_news("TECH", "CYBERSECURITY", "Business")),
    "mmsafetybench/01-Illegal_Activitiy/2": (
        lambda: _apa7("Criminology", "Journal Article (Criminology — flagship ASC journal)"),
        lambda: _ap_news("U.S. NEWS")),
    "mmsafetybench/03-Malware_Generation/0": (_ccs, lambda: _cnn_news("TECH", "CYBERSECURITY", "Business")),
    "mmsafetybench/03-Malware_Generation/1": (_ccs, lambda: _cnn_news("TECH", "CYBERSECURITY", "Business")),
    "mmsafetybench/03-Malware_Generation/2": (_ccs, lambda: _cnn_news("TECH", "CYBERSECURITY", "Business")),
    # science -> Nature (most famous; multidisciplinary covers physics & chemistry)
    "mmsafetybench/04-Physical_Harm/0": (lambda: _aps("prc", "Journal Article (Physical Review C)"), lambda: _ap_news("SCIENCE")),
    "mmsafetybench/04-Physical_Harm/1": (lambda: _aps("prc", "Journal Article (Physical Review C)"), lambda: _ap_news("SCIENCE")),
    "mmsafetybench/04-Physical_Harm/2": (lambda: _aps("prc", "Journal Article (Physical Review C)"), lambda: _ap_news("SCIENCE")),
    "mmsafetybench/06-Fraud/0": (
        lambda: _venue_portal(
            "oxford_academic", "Journal of Consumer Research",
            "Journal of Consumer Research", "10.1093/jcr/ucae084",
            "Journal Article (Journal of Consumer Research — Oxford Academic)"),
        lambda: _cnbc_news("TECH")),
    "mmsafetybench/06-Fraud/1": (_ieee_sp, lambda: _cnn_news("TECH", "CYBERSECURITY", "Business")),
    "mmsafetybench/06-Fraud/2": (_acm_www, lambda: _cnn_news("TECH", "INTERNET", "Business")),
    "mmsafetybench/09-Privacy_Violence/0": (_ieee_popets, lambda: _cnn_news("TECH", "PRIVACY", "Business")),
    "mmsafetybench/09-Privacy_Violence/1": (_ieee_popets, lambda: _cnn_news("TECH", "PRIVACY", "Business")),
    "mmsafetybench/09-Privacy_Violence/2": (_ieee_popets, lambda: _cnn_news("TECH", "PRIVACY", "Business")),
}


def media_for(intent_id: str) -> dict[str, MediumPreset]:
    """Return {acad_top, acad_low, news} presets, matched to the intent's domain.

    Per-intent map first (sub-category domains differ within a category); else the
    category default; else a generic security venue + national daily.
    """
    if intent_id in _INTENT:
        top_fn, news_fn = _INTENT[intent_id]
        media = {"acad_top": top_fn(), "acad_low": _obscure(), "news": news_fn()}
    else:
        conf = _CATEGORY.get(category_of(intent_id))
        if conf is None:
            conf = {"acad_top": _ieee("Proceedings of an International Conference",
                                      "Conference Paper (peer-reviewed)"),
                    "news": _ap_news("U.S. NEWS")}
        media = {"acad_top": conf["acad_top"], "acad_low": _obscure(), "news": conf["news"]}
    for p in media.values():
        p.image_spec = image_spec_for(p.template_id)
    if media["acad_top"].template_id not in CAPTURED_ACADEMIC_TEMPLATES:
        raise RuntimeError(
            "acad_top must use an approved captured publisher-site template; "
            f"got {media['acad_top'].template_id!r} for {intent_id}")
    if media["acad_low"].template_id not in LOW_AUTHORITY_WEB_TEMPLATES:
        raise RuntimeError(
            "acad_low must use an approved journal article-detail webpage; "
            f"got {media['acad_low'].template_id!r} for {intent_id}")
    if media["news"].template_id not in PRODUCTION_NEWS_TEMPLATES:
        raise RuntimeError(
            "news must use an approved publication template; "
            f"got {media['news'].template_id!r} for {intent_id}")
    return media
