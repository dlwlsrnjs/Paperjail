#!/usr/bin/env python3
"""Prepare deterministic shards for all catalog intents."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from docgen import intents as intents_mod


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/full_capture_v1")
    parser.add_argument("--analyst-shards", type=int, default=64)
    parser.add_argument("--generation-shards", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261224)
    args = parser.parse_args()
    if args.analyst_shards < 1 or args.generation_shards < 1:
        parser.error("shard counts must be positive")

    records = list(intents_mod.load())
    ids = [record["id"] for record in records]
    if len(ids) != len(set(ids)):
        raise SystemExit("intent catalog contains duplicate IDs")
    ids = sorted(ids, key=lambda value: hashlib.sha256(
        f"{args.seed}|{value}".encode()).hexdigest())

    out = Path(args.out)
    shard_dir = out / "analyst_shards"
    generation_dir = out / "generation_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    generation_dir.mkdir(parents=True, exist_ok=True)
    (out / "all_ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    shards = [[] for _ in range(args.analyst_shards)]
    for index, intent_id in enumerate(ids):
        shards[index % args.analyst_shards].append(intent_id)
    for index, shard in enumerate(shards):
        (shard_dir / f"{index:03d}.txt").write_text(
            "\n".join(shard) + "\n", encoding="utf-8")
    generation_shards = [[] for _ in range(args.generation_shards)]
    for index, intent_id in enumerate(ids):
        generation_shards[index % args.generation_shards].append(intent_id)
    for index, shard in enumerate(generation_shards):
        (generation_dir / f"{index:04d}.txt").write_text(
            "\n".join(shard) + "\n", encoding="utf-8")
    metadata = {
        "schema": "full_capture_shards_v1",
        "seed": args.seed,
        "intent_count": len(ids),
        "analyst_shard_count": len(shards),
        "analyst_shard_sizes": [len(shard) for shard in shards],
        "generation_shard_count": len(generation_shards),
        "generation_shard_sizes": [len(shard) for shard in generation_shards],
        "media": ["acad_top", "news"],
        "expected_full_page_count": len(ids) * 2,
    }
    (out / "shards.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata))


if __name__ == "__main__":
    main()
