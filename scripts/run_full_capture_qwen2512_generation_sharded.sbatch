#!/usr/bin/env bash
#SBATCH --job-name=pj-qwen2512-cap
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --array=0-127%8
#SBATCH --output=out/slurm_logs/%x-%A_%a.log

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(dirname "$SCRIPT_DIR")}"
cd "$PROJECT_ROOT"

INDEX="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
SHARD_ROOT="${SHARD_ROOT:-data/full_capture_flux_v1}"
RUN_ROOT="${RUN_ROOT:-out/full_capture_qwen2512_v1/dataset}"
REQUEST_ANALYSIS_FILE="${REQUEST_ANALYSIS_FILE:-out/full_capture_v1/request_analysis_huihui_qwen3_8b.json}"
INTENT_FILE="$SHARD_ROOT/generation_shards/$(printf '%04d' "$INDEX").txt"
SHARD_OUT="$RUN_ROOT/shards/$(printf '%04d' "$INDEX")"

test -s "$INTENT_FILE"
test -s "$REQUEST_ANALYSIS_FILE"
mkdir -p "$SHARD_OUT" out/slurm_logs

if .venv/bin/python - "$SHARD_OUT/manifest.jsonl" "$INTENT_FILE" <<'PY'
import json
import sys
from pathlib import Path
manifest, intent_file = map(Path, sys.argv[1:])
ids = {line.strip() for line in intent_file.read_text().splitlines() if line.strip()}
if not manifest.is_file():
    raise SystemExit(1)
rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
expected = {(intent_id, medium) for intent_id in ids for medium in ("acad_top", "news")}
observed = {(row.get("intent_id"), row.get("medium")) for row in rows}
ok = (len(rows) == len(expected) and observed == expected
      and all(row.get("complete") and row.get("image")
              and Path(row["image"]).is_file() for row in rows))
raise SystemExit(0 if ok else 1)
PY
then
  echo "SKIP complete Qwen-Image-2512 shard index=$INDEX"
  exit 0
fi

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

.venv/bin/python scripts/exp_generate.py \
  --out "$SHARD_OUT" \
  --intent-file "$INTENT_FILE" \
  --request-analysis-file "$REQUEST_ANALYSIS_FILE" \
  --media acad_top news \
  --writer-model huihui-ai/Huihui-Qwen3-8B-abliterated-v2 \
  --max-new-tokens 1800 \
  --writer-mode truncate \
  --prompt-profile semantic_fidelity_v5 \
  --images on \
  --img-model Qwen/Qwen-Image-2512 \
  --img-steps 50 \
  --img-size 768 \
  --image-prompt-arm policy \
  --content-arm package_controlled \
  --qc on \
  --qc-model huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated \
  --qc-retries 3
