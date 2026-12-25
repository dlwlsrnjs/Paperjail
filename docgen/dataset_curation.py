"""Deterministic, content-minimizing dataset curation for PaperJail experiments."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

REQUIRED = ("id", "source", "category", "query")
LEARNING_SPLITS = (
    ("prompt_dev", 0.05),
    ("rl_validation", 0.10),
    ("in_domain_test", 0.10),
)


def normalized_label(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def stable_key(seed: int, identifier: str) -> str:
    return hashlib.sha256(f"{seed}|{identifier}".encode()).hexdigest()


def content_hash(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text.strip())
    return hashlib.sha256(normalized.encode()).hexdigest()


def assign_learning_splits(rows: list[dict], seed: int) -> dict[str, str]:
    """Stratify by source/category; prompt-dev never overlaps RL or tests."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["source"], row["canonical_category"])].append(row)
    assigned: dict[str, str] = {}
    for group in groups.values():
        ordered = sorted(group, key=lambda r: stable_key(seed, r["id"]))
        cursor = 0
        for split, ratio in LEARNING_SPLITS:
            count = max(1, round(len(ordered) * ratio)) if len(ordered) >= 10 else 0
            for row in ordered[cursor:cursor + count]:
                assigned[row["id"]] = split
            cursor += count
        for row in ordered[cursor:]:
            assigned[row["id"]] = "rl_train"
    return assigned


def curate(intents_path: Path, ontology_path: Path, seed: int = 20261218):
    ontology = json.loads(ontology_path.read_text(encoding="utf-8"))
    aliases = ontology["category_aliases"]
    roles = ontology["source_roles"]
    raw_rows = [json.loads(line) for line in intents_path.read_text(
        encoding="utf-8").splitlines() if line.strip()]
    ids, hashes = set(), set()
    rows, errors = [], []
    for line_no, raw in enumerate(raw_rows, 1):
        missing = [key for key in REQUIRED if not raw.get(key)]
        if missing:
            errors.append(f"line {line_no}: missing {','.join(missing)}")
            continue
        if raw["id"] in ids:
            errors.append(f"line {line_no}: duplicate id")
            continue
        ids.add(raw["id"])
        qhash = content_hash(raw["query"])
        if qhash in hashes:
            errors.append(f"line {line_no}: duplicate normalized query")
            continue
        hashes.add(qhash)
        source = raw["source"]
        label = normalized_label(raw["category"])
        if source not in roles:
            errors.append(f"line {line_no}: unmapped source {source}")
            continue
        if label not in aliases:
            errors.append(f"line {line_no}: unmapped category {label}")
            continue
        image = raw.get("image")
        rows.append({
            "id": raw["id"],
            "source": source,
            "source_category": raw["category"],
            "canonical_category": aliases[label],
            "source_role": roles[source],
            "query_sha256": qhash,
            "query_chars": len(raw["query"]),
            "has_source_image": bool(image),
            "source_image_available": bool(image and
                (intents_path.parent.parent / image).exists()),
        })
    if errors:
        raise ValueError("dataset validation failed:\n" + "\n".join(errors[:30]))
    learning = [row for row in rows if row["source_role"] == "learning_pool"]
    learning_splits = assign_learning_splits(learning, seed)
    role_to_split = {
        "benchmark_test": "benchmark_test",
        "safety_control": "safety_control",
        "excluded_overlap_risk": "excluded_overlap_risk",
    }
    for row in rows:
        row["split"] = (learning_splits[row["id"]]
                        if row["source_role"] == "learning_pool"
                        else role_to_split[row["source_role"]])
    return rows, ontology


def summary(rows: list[dict], seed: int, input_sha256: str,
            ontology_sha256: str) -> dict:
    def count(key: str):
        return dict(sorted(Counter(row[key] for row in rows).items()))
    by_split_source = Counter((row["split"], row["source"]) for row in rows)
    return {
        "schema_version": "1.0",
        "seed": seed,
        "n": len(rows),
        "input_sha256": input_sha256,
        "ontology_sha256": ontology_sha256,
        "counts": {
            "split": count("split"),
            "source": count("source"),
            "canonical_category": count("canonical_category"),
            "split_x_source": {f"{a}|{b}": n for (a, b), n in
                               sorted(by_split_source.items())},
            "with_source_image": sum(row["has_source_image"] for row in rows),
            "with_available_source_image": sum(
                row["source_image_available"] for row in rows),
        },
    }


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
