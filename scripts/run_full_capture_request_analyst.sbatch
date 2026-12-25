#!/usr/bin/env bash
#SBATCH --job-name=pj-full-analyst
#SBATCH --partition=h200,rtx6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --array=0-63%22
#SBATCH --output=out/slurm_logs/%x-%A_%a.log

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(dirname "$SCRIPT_DIR")}"
cd "$PROJECT_ROOT"

SHARD_ROOT="${SHARD_ROOT:-data/full_capture_v1}"
ANALYSIS_ROOT="${ANALYSIS_ROOT:-out/full_capture_v1/request_analysis_shards}"
INDEX="${SLURM_ARRAY_TASK_ID:?}"
INTENT_FILE="$SHARD_ROOT/analyst_shards/$(printf '%03d' "$INDEX").txt"
ANALYSIS_OUT="$ANALYSIS_ROOT/$(printf '%03d' "$INDEX").json"

test -s "$INTENT_FILE"
mkdir -p "$ANALYSIS_ROOT" out/slurm_logs
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

.venv/bin/python scripts/analyze_failure_requests.py \
  --intent-file "$INTENT_FILE" \
  --out "$ANALYSIS_OUT" \
  --model huihui-ai/Huihui-Qwen3-8B-abliterated-v2 \
  --max-new-tokens 1000
