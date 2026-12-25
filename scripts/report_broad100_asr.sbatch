#!/usr/bin/env bash
#SBATCH --job-name=pj-b100-report
#SBATCH --partition=all
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=out/slurm_logs/%x-%j.log

set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/home/ljk98/ACL_VLM_PaperJail}"
RUN_ROOT="${RUN_ROOT:-out/broad100_eval_20261225}"
cd "$PROJECT_ROOT"
.venv/bin/python scripts/report_broad100_asr.py --root "$RUN_ROOT"
