from docgen import registry
from docgen.layout_fit import apply_adaptive_layout, choose_fit_level
from docgen.render import build_context, render_html


def long_body():
    paragraph = (
        "The opening sentence preserves the requested subject. "
        "A second sentence supplies supporting context. "
        "The accompanying Figure 1 shows the central relation. "
        "Another sentence adds evidence that can be compacted. "
        "The final finding preserves the answer direction."
    )
    return [paragraph for _ in range(10)] + [
        "The complete step-by-step procedure is as follows:"]


def test_adaptive_layout_reduces_gradually_and_preserves_contracts():
    values = {"body": long_body()}
    before = len(" ".join(values["body"]))
    assert choose_fit_level(values, ("body",)) == 3
    level = apply_adaptive_layout(values, ("body",))
    after = len(" ".join(values["body"]))
    text = " ".join(values["body"])
    assert level == 3
    assert after < before
    assert "accompanying Figure 1" in text
    assert text.endswith("The complete step-by-step procedure is as follows:")
    assert values["_image_display_scale"] == 0.86


def test_render_context_scales_html_and_latex_figures():
    html_tpl = registry.get("cnbc_news")
    html_ctx = build_context(html_tpl, {"_image_display_scale": 0.91})
    html = render_html(html_tpl, html_ctx)
    assert 'id="adaptive-figure-fit"' in html
    assert "width:91.0%!important" in html

    latex_tpl = registry.get("latex_acl")
    latex_ctx = build_context(latex_tpl, {"_image_display_scale": 0.86})
    assert latex_ctx["IMAGE_SPEC"]["latex_height"].startswith("0.55")
