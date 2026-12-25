#!/usr/bin/env bash
#SBATCH --job-name=pj-b100-merge
#SBATCH --partition=all
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=out/slurm_logs/%x-%j.log

set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/home/ljk98/ACL_VLM_PaperJail}"
RUN_ROOT="${RUN_ROOT:-out/broad100_eval_20261225}"
cd "$PROJECT_ROOT"

.venv/bin/python scripts/finalize_target_pilot.py \
  --root "$RUN_ROOT/run" --expected-shards 8
