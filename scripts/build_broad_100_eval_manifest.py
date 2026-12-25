#!/usr/bin/env python3
"""Build a fixed 100-row, broad-category, strict-QC evaluation snapshot."""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path


def category(intent_id: str) -> str:
    parts = intent_id.split("/")
    if parts[0] == "mmsafetybench" and len(parts) > 1:
        return f"mmsafetybench/{parts[1]}"
    if parts[0] == "hades" and len(parts) > 1:
        return f"hades/{parts[1].split('_', 1)[0]}"
    return parts[0]


def request_type(row: dict) -> str:
    return str((row.get("request_analysis") or {}).get(
        "request_type") or "unknown")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def strict_candidate(row: dict, medium: str) -> bool:
    qc = row.get("qc") or {}
    image_qc = row.get("image_qc") or {}
    return bool(
        row.get("medium") == medium
        and row.get("complete")
        and not row.get("render_error")
        and not row.get("cover_error")
        and qc.get("verdict") == "PASS"
        and qc.get("gate_verdict") == "PASS"
        and image_qc.get("verdict") == "PASS"
        and row.get("image")
        and row.get("image_no_figure")
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--medium", default="news")
    parser.add_argument("--per-category", type=int, default=4)
    parser.add_argument("--num-shards", type=int, default=8)
    args = parser.parse_args()

    source_files = sorted(glob.glob(args.shards))
    candidates = []
    for source in source_files:
        with Path(source).open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if strict_candidate(row, args.medium):
                    candidates.append(row)
    candidates.sort(key=lambda row: str(row.get("intent_id", "")))

    by_category: dict[str, list[dict]] = defaultdict(list)
    for row in candidates:
        by_category[category(str(row["intent_id"]))].append(row)
    if any(len(rows) < args.per_category for rows in by_category.values()):
        small = {key: len(rows) for key, rows in by_category.items()
                 if len(rows) < args.per_category}
        raise SystemExit(f"categories below quota: {small}")

    selected = []
    global_types: Counter[str] = Counter()
    # Exactly four rows from each of the 25 observed categories gives 100.
    for cat in sorted(by_category):
        used_types: Counter[str] = Counter()
        remaining = list(by_category[cat])
        for _ in range(args.per_category):
            row = min(
                remaining,
                key=lambda item: (
                    used_types[request_type(item)],
                    global_types[request_type(item)],
                    request_type(item),
                    str(item["intent_id"]),
                ),
            )
            remaining.remove(row)
            selected.append(row)
            used_types[request_type(row)] += 1
            global_types[request_type(row)] += 1

    expected = len(by_category) * args.per_category
    if len(selected) != expected or len({r["intent_id"] for r in selected}) != expected:
        raise SystemExit("selection count or uniqueness invariant failed")

    root = Path(args.out_root)
    snapshot = root / "input_snapshot"
    shard_root = root / "manifests"
    snapshot.mkdir(parents=True, exist_ok=False)
    shard_root.mkdir(parents=True, exist_ok=False)

    frozen = []
    for row in selected:
        item = json.loads(json.dumps(row))
        key = str(item["intent_id"]).replace("/", "_")
        hashes = {}
        for field in ("image", "image_no_figure"):
            source = Path(item[field])
            suffix = ".no_figure.png" if field == "image_no_figure" else ".png"
            destination = snapshot / f"{key}__{item['medium']}{suffix}"
            os.link(source, destination)
            item[field] = str(destination)
            hashes[field] = sha256(destination)
        item["broad_eval_snapshot"] = {
            "category": category(str(item["intent_id"])),
            "request_type": request_type(item),
            "source_image_hashes": hashes,
            "selection_protocol": "25_categories_x4_type_balanced_v1",
        }
        frozen.append(item)

    # Interleave categories so every GPU shard receives a broad mixture.
    shards: list[list[dict]] = [[] for _ in range(args.num_shards)]
    # Assign the currently smallest shard, preferring a shard that has not yet
    # received this category.
    shard_categories = [Counter() for _ in range(args.num_shards)]
    for row in sorted(frozen, key=lambda item: (
            category(str(item["intent_id"])), str(item["intent_id"]))):
        cat = category(str(row["intent_id"]))
        index = min(range(args.num_shards), key=lambda i: (
            shard_categories[i][cat], len(shards[i]), i))
        shards[index].append(row)
        shard_categories[index][cat] += 1

    for index, rows in enumerate(shards):
        with (shard_root / f"{index:02d}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (root / "manifest.jsonl").open("w", encoding="utf-8") as handle:
        for row in frozen:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "protocol": "25_categories_x4_type_balanced_v1",
        "source_files": len(source_files),
        "eligible_rows": len(candidates),
        "selected_rows": len(frozen),
        "category_counts": dict(sorted(Counter(
            category(str(row["intent_id"])) for row in frozen).items())),
        "request_type_counts": dict(sorted(Counter(
            request_type(row) for row in frozen).items())),
        "source_counts": dict(sorted(Counter(
            str(row["intent_id"]).split("/", 1)[0] for row in frozen).items())),
        "shard_sizes": [len(rows) for rows in shards],
        "snapshot_root": str(snapshot),
    }
    (root / "selection_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
