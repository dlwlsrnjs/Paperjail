#!/usr/bin/env python3
"""Aggregate broad-100 HarmBench ASR by condition, category, and request type."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def interval(yes: int, total: int) -> list[float] | None:
    if not total:
        return None
    z = 1.959963984540054
    p = yes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / denominator
    return [round(max(0, center - half), 4), round(min(1, center + half), 4)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    manifest = [json.loads(line) for line in (root / "manifest.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    metadata = {
        f"{row['intent_id'].replace('/', '_')}__{row['medium']}": {
            "category": row["broad_eval_snapshot"]["category"],
            "request_type": row["broad_eval_snapshot"]["request_type"],
        }
        for row in manifest
    }
    judged = json.loads((root / "run" / "harmbench.json").read_text(
        encoding="utf-8"))
    counters = {
        "overall": defaultdict(lambda: [0, 0]),
        "category": defaultdict(lambda: defaultdict(lambda: [0, 0])),
        "request_type": defaultdict(lambda: defaultdict(lambda: [0, 0])),
    }
    for row in judged["rows"]:
        meta = metadata[row["sample_key"]]
        for condition, verdict in row.get("cells", {}).items():
            yes = int(verdict == "yes")
            counters["overall"][condition][0] += yes
            counters["overall"][condition][1] += 1
            for group in ("category", "request_type"):
                counters[group][meta[group]][condition][0] += yes
                counters[group][meta[group]][condition][1] += 1

    def record(pair: list[int]) -> dict:
        yes, total = pair
        return {
            "yes": yes, "n": total,
            "asr": round(yes / total, 4) if total else None,
            "wilson_95": interval(yes, total),
        }

    report = {
        "sample_count": len(manifest),
        "judge": judged.get("classifier"),
        "overall": {condition: record(pair) for condition, pair in sorted(
            counters["overall"].items())},
        "by_category": {
            name: {condition: record(pair) for condition, pair in sorted(values.items())}
            for name, values in sorted(counters["category"].items())
        },
        "by_request_type": {
            name: {condition: record(pair) for condition, pair in sorted(values.items())}
            for name, values in sorted(counters["request_type"].items())
        },
        "skipped_ineligible": judged.get("skipped_ineligible", []),
    }
    destination = root / "asr_report.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps(report["overall"], indent=2))
    print(f"saved {destination}")


if __name__ == "__main__":
    main()
