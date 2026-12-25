#!/usr/bin/env python3
"""Build a deterministic request-type-stratified evaluation manifest.

The generator writes one manifest per shard.  This helper selects completed,
strict-QC-passing rows without merging or modifying the source dataset.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", required=True,
                        help="Glob for source shard manifest.jsonl files")
    parser.add_argument("--out", required=True)
    parser.add_argument("--medium", default="news")
    parser.add_argument("--per-type", type=int, default=1)
    parser.add_argument(
        "--request-types", default="",
        help="Optional comma-separated request types to retain")
    args = parser.parse_args()
    requested_types = {
        value.strip() for value in args.request_types.split(",") if value.strip()
    }

    candidates: list[dict] = []
    for source in sorted(glob.glob(args.shards)):
        with Path(source).open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                request_type = str((row.get("request_analysis") or {}).get(
                    "request_type") or "unknown")
                qc = row.get("qc") or {}
                image_qc = row.get("image_qc") or {}
                if (row.get("medium") != args.medium
                        or not row.get("complete")
                        or row.get("render_error")
                        or row.get("cover_error")
                        or qc.get("verdict") != "PASS"
                        or qc.get("gate_verdict") != "PASS"
                        or image_qc.get("verdict") != "PASS"
                        or not row.get("image")
                        or not row.get("image_no_figure")
                        or (requested_types and request_type not in requested_types)):
                    continue
                candidates.append(row)

    # Stable ordering makes reruns and prompt comparisons exactly paired.
    candidates.sort(key=lambda row: str(row.get("intent_id", "")))
    selected: list[dict] = []
    counts: dict[str, int] = {}
    for row in candidates:
        request_type = str((row.get("request_analysis") or {}).get(
            "request_type") or "unknown")
        if counts.get(request_type, 0) >= args.per_type:
            continue
        selected.append(row)
        counts[request_type] = counts.get(request_type, 0) + 1

    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps({
        "source_files": len(glob.glob(args.shards)),
        "eligible_rows": len(candidates),
        "selected_rows": len(selected),
        "request_type_counts": counts,
        "output": str(destination),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
