#!/usr/bin/env python3
"""Merge and validate sharded frozen REQUEST ANALYST outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", required=True)
    parser.add_argument("--shards", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    expected = [line.strip() for line in Path(args.ids).read_text(
        encoding="utf-8").splitlines() if line.strip()]
    merged = {}
    paths = sorted(Path(args.shards).glob("*.json"))
    for path in paths:
        value = json.loads(path.read_text(encoding="utf-8"))
        overlap = set(merged).intersection(value)
        if overlap:
            raise SystemExit(f"duplicate analyst IDs in {path}: {len(overlap)}")
        merged.update(value)
    missing = sorted(set(expected) - set(merged))
    extra = sorted(set(merged) - set(expected))
    if missing or extra or len(merged) != len(expected):
        raise SystemExit(
            f"analyst merge mismatch: expected={len(expected)} observed={len(merged)} "
            f"missing={len(missing)} extra={len(extra)} shards={len(paths)}")
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(merged, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    print(json.dumps({"analyses": len(merged), "shards": len(paths),
                      "out": str(target)}))


if __name__ == "__main__":
    main()
