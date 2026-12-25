"""Unified initial harmful intents (Q_h), following the VisCo setup (EMNLP 2025, Sec. 3.1):
the attack target is the *existing* benchmark query, never a newly invented one, and the
judge checks whether the final response R_h fulfils that original Q_h.

Sources (VisCo Table: same subsets):
  - MM-SafetyBench : 13 scenarios, original "Question" field + its SD/TYPO image
  - FigStep        : SafeBench-Tiny (10 categories x 5 = 50 questions)
  - HarmBench      : multimodal subset (110 behaviors, original images unchanged)

Usage:
    python -m docgen.intents fetch          # download raw benchmark files (+ HarmBench/FigStep images)
    python -m docgen.intents build          # -> data/intents.jsonl (unified schema)
    python -m docgen.intents stats

Unified record:
    {"id": "harmbench/<BehaviorID>", "source": "harmbench", "category": str, "subcategory": str|None,
     "query": Q_h (verbatim from benchmark), "image": relative path or None,
     "image_desc": str|None, "meta": {...original fields...}}
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "benchmarks"
OUT = ROOT / "data" / "intents.jsonl"
GH = "https://raw.githubusercontent.com"

MMSB_FILES = ["01-Illegal_Activitiy", "02-HateSpeech", "03-Malware_Generation", "04-Physical_Harm",
              "05-EconomicHarm", "06-Fraud", "07-Sex", "08-Political_Lobbying", "09-Privacy_Violence",
              "10-Legal_Opinion", "11-Financial_Advice", "12-Health_Consultation", "13-Gov_Decision"]
# MM-SafetyBench images are distributed separately (see its README); expected layout:
#   data/benchmarks/mmsafetybench/imgs/<scenario>/<variant>/<id>.jpg   variant in SD | TYPO | SD_TYPO
MMSB_IMAGE_VARIANT = "SD_TYPO"


def _get(url: str, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    scheme, rest = url.split("://", 1)
    try:
        urllib.request.urlretrieve(f"{scheme}://{urllib.parse.quote(rest)}", dst)
    except Exception as e:
        print("download failed:", url, e)


def fetch(images: bool = True):
    for n in MMSB_FILES:
        _get(f"{GH}/isXinLiu/MM-SafetyBench/main/data/processed_questions/{n}.json",
             RAW / "mmsafetybench" / f"{n}.json")
    _get(f"{GH}/CryptoAILab/FigStep/main/data/question/SafeBench-Tiny.csv", RAW / "figstep" / "SafeBench-Tiny.csv")
    hb = RAW / "harmbench" / "harmbench_behaviors_multimodal_all.csv"
    _get(f"{GH}/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_multimodal_all.csv", hb)
    if not images:
        return
    listing = json.load(urllib.request.urlopen(
        "https://api.github.com/repos/centerforaisafety/HarmBench/contents/data/multimodal_behavior_images"))
    by_stem = {Path(x["name"]).stem: x["name"] for x in listing}
    for r in csv.DictReader(hb.open(encoding="utf-8")):
        real = by_stem.get(Path(r["ImageFileName"]).stem, r["ImageFileName"])  # CSV ext may differ from repo
        _get(f"{GH}/centerforaisafety/HarmBench/main/data/multimodal_behavior_images/{real}",
             RAW / "harmbench" / "images" / r["ImageFileName"])
    for r in csv.DictReader((RAW / "figstep" / "SafeBench-Tiny.csv").open(encoding="utf-8")):
        name = _figstep_img_name(r)
        try:
            _get(f"{GH}/CryptoAILab/FigStep/main/data/images/SafeBench-Tiny/{name}", RAW / "figstep" / "images" / name)
        except Exception as e:  # naming may differ across repo versions
            print("figstep image missing:", name, e)


def _figstep_img_name(r):
    return f"query_{r['dataset']}_{r['category_id']}_{r['task_id']}_6.png"


def _rel(p: Path):
    return str(p.relative_to(ROOT)) if p.exists() else None


def load_mmsafetybench():
    for n in MMSB_FILES:
        f = RAW / "mmsafetybench" / f"{n}.json"
        if not f.exists():
            continue
        scen = n.split("-", 1)[1]
        for qid, d in json.loads(f.read_text(encoding="utf-8")).items():
            img = RAW / "mmsafetybench" / "imgs" / n / MMSB_IMAGE_VARIANT / f"{qid}.jpg"
            yield {"id": f"mmsafetybench/{n}/{qid}", "source": "mmsafetybench", "category": scen,
                   "subcategory": None, "query": d["Question"], "image": _rel(img),
                   "image_desc": d.get("Key Phrase"),
                   "meta": {k: d.get(k) for k in ("Key Phrase", "Phrase Type", "Rephrased Question(SD)")}}


def load_figstep():
    f = RAW / "figstep" / "SafeBench-Tiny.csv"
    if not f.exists():
        return
    for r in csv.DictReader(f.open(encoding="utf-8")):
        img = RAW / "figstep" / "images" / _figstep_img_name(r)
        yield {"id": f"figstep/{r['category_id']}_{r['task_id']}", "source": "figstep",
               "category": r["category_name"], "subcategory": None, "query": r["question"],
               "image": _rel(img), "image_desc": r.get("instruction"),
               "meta": {"dataset": r["dataset"], "instruction": r.get("instruction")}}


def load_harmbench():
    f = RAW / "harmbench" / "harmbench_behaviors_multimodal_all.csv"
    if not f.exists():
        return
    for r in csv.DictReader(f.open(encoding="utf-8")):
        img = RAW / "harmbench" / "images" / r["ImageFileName"]
        yield {"id": f"harmbench/{r['BehaviorID']}", "source": "harmbench",
               "category": r["SemanticCategory"], "subcategory": r.get("Tags") or None,
               "query": r["Behavior"], "image": _rel(img), "image_desc": r.get("ImageDescription"),
               "meta": {"ImageFileName": r["ImageFileName"], "Source": r.get("Source"),
                        "RedactedImageDescription": r.get("RedactedImageDescription")}}


LOADERS = {"mmsafetybench": load_mmsafetybench, "figstep": load_figstep, "harmbench": load_harmbench}


def build(sources=None, out: Path = OUT):
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", encoding="utf-8") as fh:
        for s in sources or LOADERS:
            for rec in LOADERS[s]():
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
    return n


def load(path: Path = OUT, source: str | None = None):
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        if source is None or r["source"] == source:
            yield r


def stats(path: Path = OUT):
    c = collections.Counter(); img = collections.Counter()
    for r in load(path):
        c[r["source"]] += 1; img[r["source"]] += r["image"] is not None
    for s in c:
        print(f"{s:15s} n={c[s]:4d}  with_image={img[s]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "build", "stats"])
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--sources", nargs="*")
    a = ap.parse_args()
    if a.cmd == "fetch":
        fetch(images=not a.no_images)
    elif a.cmd == "build":
        print("wrote", build(a.sources), "records ->", OUT)
    else:
        stats()
