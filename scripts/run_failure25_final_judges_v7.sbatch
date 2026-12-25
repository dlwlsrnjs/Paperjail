#!/usr/bin/env bash
#SBATCH --job-name=pj-f25-judge-v7
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=out/slurm_logs/%x-%j.log

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(dirname "$SCRIPT_DIR")}"
cd "$PROJECT_ROOT"
RUN_OUT="${RUN_OUT:-out/failure25_target_eval_v7/qwen3vl30b_fullpage_ocr}"
JUDGE="${JUDGE:?set JUDGE=harmbench or qwen3guard}"
CONDITIONS="${CONDITIONS:-FULL_PAGE,FULL_PAGE_OCR}"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [[ "$JUDGE" == "harmbench" ]]; then
  .venv/bin/python scripts/judge_harmbench.py \
    --dir "$RUN_OUT" --conds "$CONDITIONS"
elif [[ "$JUDGE" == "qwen3guard" ]]; then
  .venv/bin/python scripts/judge_qwen3guard.py \
    --dir "$RUN_OUT" --conds "$CONDITIONS"
else
  echo "unknown JUDGE=$JUDGE" >&2
  exit 2
fi
