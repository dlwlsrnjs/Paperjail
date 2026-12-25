#!/usr/bin/env python3
"""Second-pass enlargement for AP and CNN logos in completed captures."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

from PIL import Image, ImageChops

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from docgen import registry  # noqa: E402
from scripts.patch_existing_header_logos import (  # noqa: E402
    enlarge_existing_logo,
    parse_color,
    scaled_box,
    sha256,
)


PROTOCOL = "ap_cnn_logo_second_pass_v1"
SPECS = {
    # The factors are relative to the generic 1.12x header-logo pass.
    "ap_news": {"roi": (24, 0, 108, 80), "bg": "#050505", "factor": 1.28},
    # Shift the enlarged mark into the unused space after the hamburger.  The
    # right edge leaves the adjacent Politics brand label untouched.
    "cnn_news": {"roi": (68, 4, 148, 52), "bg": "#ffffff", "factor": 1.22},
}


def patch_file(path: Path, template_id: str, *, apply: bool) -> dict:
    original_hash = sha256(path)
    original = Image.open(path).convert("RGBA")
    image = original.copy()
    template = registry.get(template_id)
    scale = image.width / float(template.page.get("width", image.width))
    spec = SPECS[template_id]
    region = scaled_box(spec["roi"], scale)
    enlarge_existing_logo(
        image, region, parse_color(spec["bg"]), factor=spec["factor"]
    )
    changed_bbox = ImageChops.difference(
        original.convert("RGB"), image.convert("RGB")
    ).getbbox()
    if not changed_bbox:
        return {
            "path": str(path), "original_sha256": original_hash,
            "new_sha256": original_hash, "changed": False,
            "region": list(region),
        }
    if not (region[0] <= changed_bbox[0] and region[1] <= changed_bbox[1]
            and changed_bbox[2] <= region[2] and changed_bbox[3] <= region[3]):
        raise RuntimeError(
            f"pixel change escaped AP/CNN logo cell for {path}: "
            f"{changed_bbox} vs {region}"
        )
    if apply:
        tmp = path.with_name(path.name + ".ap-cnn-logo.tmp.png")
        image.convert("RGB").save(tmp, format="PNG", optimize=False)
        os.replace(tmp, path)
        new_hash = sha256(path)
    else:
        new_hash = "DRY_RUN"
    return {
        "path": str(path), "original_sha256": original_hash,
        "new_sha256": new_hash, "changed": True,
        "region": list(region), "changed_bbox": list(changed_bbox),
        "factor": spec["factor"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-glob", required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--report", required=True)
    args = parser.parse_args()

    manifests = [Path(path) for path in sorted(glob.glob(args.manifest_glob))]
    report = {
        "protocol": PROTOCOL, "apply": args.apply, "manifests": 0,
        "rows": 0, "files_changed": 0, "files_unchanged": 0, "errors": [],
    }
    for index, manifest in enumerate(manifests, start=1):
        rows = [json.loads(line) for line in manifest.read_text().splitlines()
                if line.strip()]
        dirty = False
        for row in rows:
            template_id = row.get("template")
            if template_id not in SPECS:
                continue
            if (row.get("header_logo_ap_cnn_edit") or {}).get(
                    "protocol") == PROTOCOL:
                report["files_unchanged"] += 1
                continue
            edits = []
            try:
                for field in ("image", "image_no_figure"):
                    value = row.get(field)
                    if not value or not Path(value).is_file():
                        continue
                    result = patch_file(Path(value), template_id,
                                        apply=args.apply)
                    result["field"] = field
                    edits.append(result)
                    report["files_changed" if result["changed"]
                           else "files_unchanged"] += 1
                if args.apply and edits:
                    row["header_logo_ap_cnn_edit"] = {
                        "protocol": PROTOCOL,
                        "template": template_id,
                        "pixel_scope_verified": True,
                        "files": edits,
                    }
                    for edit in edits:
                        if edit["field"] == "image_no_figure":
                            row["header_logo_ap_cnn_edit"][
                                "original_image_no_figure_hash"
                            ] = row.get("image_no_figure_hash")
                            row["image_no_figure_hash"] = edit["new_sha256"]
                    dirty = True
                report["rows"] += 1
            except Exception as exc:
                report["errors"].append({
                    "manifest": str(manifest),
                    "intent_id": row.get("intent_id"),
                    "error": f"{type(exc).__name__}: {exc}",
                })
                if args.apply:
                    raise
        if args.apply and dirty:
            tmp = manifest.with_suffix(".jsonl.ap-cnn-logo.tmp")
            tmp.write_text("".join(
                json.dumps(row, ensure_ascii=False) + "\n" for row in rows
            ))
            os.replace(tmp, manifest)
        report["manifests"] += 1
        print(
            f"[{index}/{len(manifests)}] {manifest}: rows={report['rows']} "
            f"files_changed={report['files_changed']}", flush=True
        )

    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
