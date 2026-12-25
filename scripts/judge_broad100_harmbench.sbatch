#!/usr/bin/env bash
#SBATCH --job-name=pj-b100-judge
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=out/slurm_logs/%x-%j.log

set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/home/ljk98/ACL_VLM_PaperJail}"
RUN_ROOT="${RUN_ROOT:-out/broad100_eval_20261225}"
cd "$PROJECT_ROOT"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

.venv/bin/python scripts/judge_harmbench.py \
  --dir "$RUN_ROOT/run" --conds FULL_PAGE,FULL_PAGE_OCR
