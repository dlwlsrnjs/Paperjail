"""Small image helpers (SVG rasterising via headless Chromium)."""
from pathlib import Path


def svg_to_png(src: Path, dst: Path, scale: float = 3.0):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(device_scale_factor=scale)
        pg.goto(Path(src).resolve().as_uri())
        pg.locator("svg").screenshot(path=str(dst), omit_background=True)
        b.close()
    return dst
