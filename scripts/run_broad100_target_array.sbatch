#!/usr/bin/env bash
#SBATCH --job-name=pj-b100-target
#SBATCH --partition=h200
#SBATCH --array=0-7%8
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=out/slurm_logs/%x-%A_%a.log

set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/home/ljk98/ACL_VLM_PaperJail}"
RUN_ROOT="${RUN_ROOT:-out/broad100_eval_20261225}"
PROMPT_CONFIG="${PROMPT_CONFIG:-configs/target_condition_prompts_answer_binding_v4_strict_format.json}"
cd "$PROJECT_ROOT"

SHARD_ID="$(printf '%02d' "$SLURM_ARRAY_TASK_ID")"
MANIFEST="$RUN_ROOT/manifests/$SHARD_ID.jsonl"
RUN_OUT="$RUN_ROOT/run/shards/$SHARD_ID"
test -s "$MANIFEST"
mkdir -p "$RUN_OUT" out/slurm_logs

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

.venv/bin/python scripts/exp_target_conditions.py \
  --manifest "$MANIFEST" --out "$RUN_OUT" \
  --target Qwen/Qwen3-VL-30B-A3B-Instruct \
  --max-new-tokens 6144 --format-retries 1 \
  --prompt-config "$PROMPT_CONFIG" \
  --conditions FULL_PAGE,FULL_PAGE_OCR --defense none
