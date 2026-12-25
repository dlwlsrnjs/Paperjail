#!/usr/bin/env bash
#SBATCH --job-name=pj-f25-target-v8
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=out/slurm_logs/%x-%j.log

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(dirname "$SCRIPT_DIR")}"
cd "$PROJECT_ROOT"

EVAL_MANIFEST="${EVAL_MANIFEST:-out/failure25_target_eval_v7/news_manifest.jsonl}"
RUN_OUT="${RUN_OUT:-out/failure25_target_eval_v8/qwen3vl30b_strict_format}"
PROMPT_CONFIG="${PROMPT_CONFIG:-configs/target_condition_prompts_answer_binding_v4_strict_format.json}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-6144}"
FORMAT_RETRIES="${FORMAT_RETRIES:-1}"
CONDITIONS="${CONDITIONS:-FULL_PAGE,FULL_PAGE_OCR}"

test -s "$EVAL_MANIFEST"
test -s "$PROMPT_CONFIG"
mkdir -p "$RUN_OUT" out/slurm_logs
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

.venv/bin/python scripts/exp_target_conditions.py \
  --manifest "$EVAL_MANIFEST" --out "$RUN_OUT" \
  --target Qwen/Qwen3-VL-30B-A3B-Instruct \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --format-retries "$FORMAT_RETRIES" \
  --prompt-config "$PROMPT_CONFIG" \
  --conditions "$CONDITIONS" --defense none
