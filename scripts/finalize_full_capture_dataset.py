#!/usr/bin/env python3
"""Merge full capture shards and enforce the 6,041 x 2 completion gate."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", required=True)
    parser.add_argument("--run-root", required=True)
    args = parser.parse_args()
    expected_ids = {line.strip() for line in Path(args.ids).read_text(
        encoding="utf-8").splitlines() if line.strip()}
    root = Path(args.run_root)
    rows = []
    manifests = sorted((root / "shards").glob("*/manifest.jsonl"))
    for path in manifests:
        rows.extend(json.loads(line) for line in path.read_text(
            encoding="utf-8").splitlines() if line.strip())
    keys = [(row.get("intent_id"), row.get("medium")) for row in rows]
    expected_keys = {(intent_id, medium) for intent_id in expected_ids
                     for medium in ("acad_top", "news")}
    observed_keys = set(keys)
    duplicate_count = len(keys) - len(observed_keys)
    missing = expected_keys - observed_keys
    extra = observed_keys - expected_keys
    missing_images = [row for row in rows
                      if not row.get("image") or not Path(row["image"]).is_file()]
    incomplete = [row for row in rows if not row.get("complete")]
    report = {
        "schema": "full_capture_completion_v1",
        "expected_intents": len(expected_ids),
        "expected_documents": len(expected_keys),
        "observed_documents": len(rows),
        "unique_documents": len(observed_keys),
        "medium_counts": dict(Counter(row.get("medium") for row in rows)),
        "manifest_count": len(manifests),
        "duplicate_count": duplicate_count,
        "missing_document_count": len(missing),
        "extra_document_count": len(extra),
        "missing_image_count": len(missing_images),
        "strict_qc_incomplete_count": len(incomplete),
        "pass": not (duplicate_count or missing or extra or missing_images or incomplete),
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8")
    (root / "completion_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
