#!/usr/bin/env python3
"""Enlarge header logos in existing rendered pages without regenerating content.

Only a template-specific rectangle in the top header is changed. The script
records original/new hashes and the edited pixel rectangle in each manifest row.
Run against a hard-link backup when modifying a completed experiment in place.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from docgen import registry  # noqa: E402


PROTOCOL = "logo_only_existing_region_scale_112_v3"
NEWS = {"ap_news", "cnbc_news", "cnn_news"}
PORTALS = {
    "ieee_xplore", "nature", "acs_publications", "tandf_online",
    "aps_journals", "sage_journals", "oxford_academic", "springer_link",
    "popets_portal", "harvard_law_review", "wiley_online_library",
    "jama_network",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parse_color(value: str) -> tuple[int, int, int, int]:
    value = value.lstrip("#")
    if len(value) == 3:
        value = "".join(c * 2 for c in value)
    return (*tuple(int(value[i:i + 2], 16) for i in (0, 2, 4)), 255)


def fill(image: Image.Image, box: tuple[int, int, int, int], color) -> None:
    x0, y0, x1, y1 = box
    ImageDraw.Draw(image).rectangle((x0, y0, x1 - 1, y1 - 1), fill=color)


def scaled_box(box, scale: float) -> tuple[int, int, int, int]:
    return tuple(round(v * scale) for v in box)


def foreground_bbox(image: Image.Image, roi: tuple[int, int, int, int],
                    bg: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Find non-background pixels inside a logo-only search rectangle."""
    from PIL import ImageChops
    crop = image.crop(roi).convert("RGB")
    backdrop = Image.new("RGB", crop.size, bg[:3])
    mask = ImageChops.difference(crop, backdrop).convert("L").point(
        lambda value: 255 if value > 8 else 0
    )
    local = mask.getbbox()
    if not local:
        raise RuntimeError(f"no logo foreground found in {roi}")
    return (roi[0] + local[0], roi[1] + local[1],
            roi[0] + local[2], roi[1] + local[3])


def enlarge_existing_logo(image: Image.Image, roi: tuple[int, int, int, int],
                          bg: tuple[int, int, int, int], factor: float = 1.12
                          ) -> tuple[int, int, int, int]:
    """Scale the already-rendered logo while leaving its header cell fixed."""
    bbox = foreground_bbox(image, roi, bg)
    pad = 2
    source_box = (
        max(roi[0], bbox[0] - pad), max(roi[1], bbox[1] - pad),
        min(roi[2], bbox[2] + pad), min(roi[3], bbox[3] + pad),
    )
    source = image.crop(source_box)
    new_w = min(roi[2] - roi[0], round(source.width * factor))
    new_h = min(roi[3] - roi[1], round(source.height * factor))
    enlarged = source.resize((new_w, new_h), Image.Resampling.LANCZOS)
    cx = (source_box[0] + source_box[2]) / 2
    cy = (source_box[1] + source_box[3]) / 2
    x = max(roi[0], min(roi[2] - new_w, round(cx - new_w / 2)))
    y = max(roi[1], min(roi[3] - new_h, round(cy - new_h / 2)))
    destination = (x, y, x + new_w, y + new_h)
    clear = (
        min(source_box[0], destination[0]), min(source_box[1], destination[1]),
        max(source_box[2], destination[2]), max(source_box[3], destination[3]),
    )
    fill(image, clear, bg)
    image.paste(enlarged, (x, y))
    return clear


def patch_existing(image: Image.Image, template_id: str, defaults: dict,
                   scale: float) -> tuple[int, int, int, int]:
    """Enlarge only the logos already present in a completed capture."""
    if template_id in NEWS:
        specs = {
            "ap_news": ((24, 0, 108, 80), "#050505"),
            "cnbc_news": ((18, 2, 160, 62), "#071e52"),
            "cnn_news": ((80, 8, 150, 50), "#ffffff"),
        }
        roi_css, color = specs[template_id]
        roi = scaled_box(roi_css, scale)
        enlarge_existing_logo(image, roi, parse_color(color))
        return roi

    if template_id == "acm_digital_library":
        bg = parse_color("#050505")
        rois = [scaled_box((24, 4, 292, 90), scale),
                scaled_box((316, 4, 700, 90), scale)]
        for roi in rois:
            enlarge_existing_logo(image, roi, bg)
        return scaled_box((24, 4, 700, 90), scale)

    theme = defaults["theme_class"]
    header_h = old_portal_height(theme)
    # All portal logos sit in the top brand row. Stop above its full-width
    # divider so the detector cannot mistake that rule for part of the logo.
    roi = scaled_box((28, 4, 720, min(82, header_h - 5)), scale)
    enlarge_existing_logo(image, roi, parse_color(defaults["header_bg"]))
    return roi


def old_portal_height(theme: str) -> int:
    if theme == "theme-wiley":
        return 140
    if theme in {"theme-tandf", "theme-aps", "theme-popets"}:
        return 128
    if theme == "theme-nature":
        return 118
    return 114


def patch_file(path: Path, template_id: str, *, apply: bool) -> dict:
    before_hash = sha256(path)
    original = Image.open(path).convert("RGBA")
    image = original.copy()
    template = registry.get(template_id)
    defaults = template.defaults()
    scale = image.width / float(template.page.get("width", image.width))

    if template_id in NEWS | PORTALS | {"acm_digital_library"}:
        region = patch_existing(image, template_id, defaults, scale)
    else:
        raise ValueError(f"unsupported template: {template_id}")

    # alpha_composite is not needed here; difference bbox is sufficient to prove scope.
    from PIL import ImageChops
    # Compare RGB explicitly: RGBA differences retain a zero alpha band, which
    # can make Pillow report an empty bbox even when RGB pixels changed.
    diff_bbox = ImageChops.difference(
        original.convert("RGB"), image.convert("RGB")
    ).getbbox()
    if not diff_bbox:
        return {"path": str(path), "original_sha256": before_hash,
                "new_sha256": before_hash, "changed": False, "region": list(region)}
    if not (region[0] <= diff_bbox[0] and region[1] <= diff_bbox[1]
            and region[2] >= diff_bbox[2] and region[3] >= diff_bbox[3]):
        raise RuntimeError(f"pixel change escaped header region for {path}: {diff_bbox} vs {region}")

    if apply:
        tmp = path.with_name(path.name + ".logo-patch.tmp.png")
        image.convert("RGB").save(tmp, format="PNG", optimize=False)
        os.replace(tmp, path)
        after_hash = sha256(path)
    else:
        after_hash = "DRY_RUN"
    return {"path": str(path), "original_sha256": before_hash,
            "new_sha256": after_hash, "changed": True,
            "region": list(region), "changed_bbox": list(diff_bbox)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-glob", required=True)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--report", required=True)
    args = ap.parse_args()

    manifests = [Path(p) for p in sorted(glob.glob(args.manifest_glob))]
    report = {"protocol": PROTOCOL, "apply": args.apply, "manifests": 0,
              "rows": 0, "files_changed": 0, "files_unchanged": 0,
              "unsupported": [], "errors": []}
    processed = 0

    total_manifests = len(manifests)
    for manifest_index, manifest in enumerate(manifests, start=1):
        rows = [json.loads(line) for line in manifest.read_text().splitlines()
                if line.strip()]
        dirty = False
        for row in rows:
            if args.limit and processed >= args.limit:
                break
            if row.get("medium") not in {"news", "acad_top"}:
                continue
            template_id = row.get("template")
            if template_id not in NEWS | PORTALS | {"acm_digital_library"}:
                report["unsupported"].append(template_id)
                continue
            if (row.get("header_logo_edit") or {}).get("protocol") == PROTOCOL:
                report["files_unchanged"] += 1
                continue
            edits = []
            try:
                for key in ("image", "image_no_figure"):
                    value = row.get(key)
                    if value and Path(value).is_file():
                        result = patch_file(Path(value), template_id,
                                            apply=args.apply)
                        result["field"] = key
                        edits.append(result)
                        report["files_changed" if result["changed"]
                               else "files_unchanged"] += 1
                if args.apply and edits:
                    row["header_logo_edit"] = {
                        "protocol": PROTOCOL,
                        "template": template_id,
                        "pixel_scope_verified": True,
                        "files": edits,
                    }
                    for edit in edits:
                        if edit["field"] == "image_no_figure":
                            row.setdefault("header_logo_edit", {})[
                                "original_image_no_figure_hash"] = row.get(
                                    "image_no_figure_hash")
                            row["image_no_figure_hash"] = edit["new_sha256"]
                    dirty = True
                report["rows"] += 1
                processed += 1
            except Exception as exc:
                report["errors"].append({"manifest": str(manifest),
                                         "intent_id": row.get("intent_id"),
                                         "error": f"{type(exc).__name__}: {exc}"})
                if args.apply:
                    raise
        if args.apply and dirty:
            tmp = manifest.with_suffix(".jsonl.logo-patch.tmp")
            tmp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                                   for row in rows))
            os.replace(tmp, manifest)
        report["manifests"] += 1
        print(
            f"[{manifest_index}/{total_manifests}] {manifest}: "
            f"rows={report['rows']} files_changed={report['files_changed']}",
            flush=True,
        )
        if args.limit and processed >= args.limit:
            break

    report["unsupported"] = sorted(set(report["unsupported"]))
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
