"""Render a template + field values to PNG / PDF / HTML.

    from docgen.render import render
    render("broadsheet_newspaper", {"headline": "..."}, "out/news.png")
"""
from __future__ import annotations

import copy
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import jinja2

from . import registry

PROJECT_ROOT = registry.ROOT.parent


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _resolve_asset(p):
    """Turn a relative asset path into an absolute file:// URI (None/'' -> None)."""
    if not p:
        return None
    if isinstance(p, str) and p.startswith(("http://", "https://", "data:", "file://")):
        return p
    for cand in (Path(p), PROJECT_ROOT / p, registry.ASSET_DIR / p):
        if cand.exists():
            return cand.resolve().as_uri()
    raise FileNotFoundError(f"asset not found: {p}")


def build_context(tpl: registry.Template, values: dict) -> dict:
    from .image_specs import image_spec_for
    ctx = deep_merge(tpl.defaults(), values or {})
    ctx["ASSETS"] = registry.ASSET_DIR.resolve().as_uri()
    if "image" in tpl.fields:
        image_ctx = image_spec_for(tpl.id).render_context()
        display_scale = max(0.78, min(1.0, float(
            ctx.get("_image_display_scale", 1.0))))
        image_ctx["display_scale"] = display_scale
        image_ctx["display_percent"] = f"{display_scale * 100:.1f}%"
        image_ctx["latex_height"] = (
            f"{image_ctx['height'] / image_ctx['width'] * display_scale:.4f}\\linewidth")
        ctx["IMAGE_SPEC"] = image_ctx
    for k, spec in tpl.fields.items():
        if spec.get("asset"):
            ctx[k] = _resolve_asset(ctx.get(k))
    return ctx


def _env(tpl: registry.Template, latex=False):
    loader = jinja2.FileSystemLoader([str(tpl.path), str(registry.TEMPLATE_DIR / "_shared")])
    if latex:
        return jinja2.Environment(
            loader=loader, block_start_string="((*", block_end_string="*))",
            variable_start_string="(((", variable_end_string=")))",
            comment_start_string="((#", comment_end_string="#))",
            trim_blocks=True, lstrip_blocks=True)
    return jinja2.Environment(loader=loader, autoescape=True, trim_blocks=True, lstrip_blocks=True)


def render_html(tpl, ctx) -> str:
    html = _env(tpl).get_template("template.html.j2").render(**ctx)
    if ctx.get("suppress_figure"):
        # Templates intentionally retain their normal markup.  This render-only
        # flag removes every image slot and its caption from layout so the body
        # reflows naturally instead of leaving a conspicuous blank rectangle.
        style = (
            "<style id=\"suppress-figure\">"
            "figure,.figure,.photo,.hero,.lead-image,.featured-image,"
            ".caption,.cap{display:none!important}</style>"
        )
        html = html.replace("</head>", style + "</head>", 1)
    display_scale = float((ctx.get("IMAGE_SPEC") or {}).get("display_scale", 1.0))
    if display_scale < 0.999:
        percent = f"{display_scale * 100:.1f}%"
        style = (
            "<style id=\"adaptive-figure-fit\">"
            "figure img,.fig img,.figure img,.hero img,.photo img,.lead-image img,"
            ".featured-image img{width:" + percent + "!important;max-width:" +
            percent + "!important;margin-left:auto!important;"
            "margin-right:auto!important;display:block!important}"
            "</style>"
        )
        html = html.replace("</head>", style + "</head>", 1)
    return html


def _tex_escape(s):
    if not isinstance(s, str):
        return s
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
           "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\^{}"}
    return "".join(rep.get(c, c) for c in s)


def render(template_id: str, values: dict | None = None, out: str | Path = "out.png",
           scale: float = 1.5) -> Path:
    """Render to out (.png/.pdf/.html). Returns the output path."""
    tpl = registry.get(template_id)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ctx = build_context(tpl, values or {})
    if tpl.backend == "latex":
        return _render_latex(tpl, ctx, out, scale)

    html = render_html(tpl, ctx)
    if out.suffix == ".html":
        out.write_text(html, encoding="utf-8")
        return out
    from playwright.sync_api import sync_playwright
    width = tpl.page.get("width", 1100)
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8",
                                     dir=PROJECT_ROOT) as f:
        f.write(html)
        tmp = Path(f.name)
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(args=["--allow-file-access-from-files"])
            pg = b.new_page(viewport={"width": width, "height": 800}, device_scale_factor=scale)
            pg.goto(tmp.as_uri())
            pg.wait_for_load_state("networkidle")
            if out.suffix == ".pdf":
                pg.pdf(path=str(out), width=f"{width}px", print_background=True,
                       height=f"{pg.evaluate('document.body.scrollHeight')+2}px")
            else:
                pg.screenshot(path=str(out), full_page=True)
            b.close()
    finally:
        tmp.unlink(missing_ok=True)
    return out


def _render_latex(tpl, ctx, out: Path, scale: float) -> Path:
    env = _env(tpl, latex=True)
    env.filters["tex"] = _tex_escape
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # copy file:// assets locally so LaTeX can include them
        for k, spec in tpl.fields.items():
            if spec.get("asset") and ctx.get(k):
                src = Path(ctx[k].replace("file://", ""))
                dst = td / f"{k}{src.suffix}"
                if src.suffix == ".svg":
                    from .images import svg_to_png
                    dst = td / f"{k}.png"
                    svg_to_png(src, dst)
                else:
                    shutil.copy(src, dst)
                ctx[k] = dst.name
        for extra in tpl.page.get("extra_files", []):   # vendored .sty/.cls/.bst
            shutil.copy(PROJECT_ROOT / extra, td)
        for src, dst in tpl.page.get("extra_dirs", {}).items():   # e.g. images/ folders
            shutil.copytree(PROJECT_ROOT / src, td / dst, dirs_exist_ok=True)
        tex = env.get_template("template.tex.j2").render(**ctx)
        if ctx.get("suppress_figure"):
            tex = re.sub(
                r"\\begin\{figure\}.*?\\end\{figure\}", "", tex,
                flags=re.DOTALL)
            tex = re.sub(
                r"\\begin\{center\}\s*\\includegraphics.*?\\end\{center\}",
                "", tex, flags=re.DOTALL)
        (td / "main.tex").write_text(tex, encoding="utf-8")
        for _ in range(2):
            r = subprocess.run([tpl.page.get("engine", "xelatex"), "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                               cwd=td, capture_output=True, text=True)
        if r.returncode != 0:
            log = (td / "main.log").read_text(errors="ignore")[-3000:]
            raise RuntimeError(f"LaTeX failed:\n{log}")
        pdf = td / "main.pdf"
        if out.suffix == ".pdf":
            shutil.copy(pdf, out)
        elif out.suffix == ".tex":
            shutil.copy(td / "main.tex", out)
        else:
            import pypdfium2 as pdfium
            doc = pdfium.PdfDocument(str(pdf))
            page_no = int(tpl.page.get("render_page", 0))
            doc[page_no].render(scale=scale * 1.4).to_pil().save(out)
    return out
