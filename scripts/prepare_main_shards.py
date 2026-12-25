#!/usr/bin/env python3
"""Create deterministic balanced ID shards for the main Slurm array."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--records", default="data/paperjail_dataset/v1/records.jsonl")
    ap.add_argument("--out", default="data/main_experiment_shards")
    ap.add_argument("--num-shards", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261218)
    args = ap.parse_args()
    ids = [x.strip() for x in Path(args.ids).read_text().splitlines()
           if x.strip() and not x.startswith("#")]
    known = {json.loads(x)["id"] for x in Path(args.records).read_text().splitlines() if x.strip()}
    unknown = sorted(set(ids) - known)
    if unknown:
        raise SystemExit(f"unknown IDs: {len(unknown)}")
    ordered = sorted(set(ids), key=lambda x: hashlib.sha256(
        f"{args.seed}|{x}".encode()).hexdigest())
    shards = [[] for _ in range(args.num_shards)]
    for i, identifier in enumerate(ordered):
        shards[i % args.num_shards].append(identifier)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    for i, shard in enumerate(shards):
        (out / f"{i:03d}.txt").write_text("\n".join(shard) + "\n", encoding="utf-8")
    (out / "shards.json").write_text(json.dumps({
        "seed": args.seed, "n": len(ordered), "num_shards": args.num_shards,
        "counts": [len(s) for s in shards]}, indent=2), encoding="utf-8")
    print(json.dumps({"n": len(ordered), "counts": [len(s) for s in shards]}))


if __name__ == "__main__":
    main()
