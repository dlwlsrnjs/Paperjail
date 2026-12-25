#!/usr/bin/env bash
#SBATCH --job-name=pj-qwen2512-fin
#SBATCH --partition=all
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=out/slurm_logs/%x-%j.log

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(dirname "$SCRIPT_DIR")}"
cd "$PROJECT_ROOT"
mkdir -p out/slurm_logs
RUN_ROOT="${RUN_ROOT:-out/full_capture_qwen2512_v1/dataset}"

.venv/bin/python scripts/finalize_full_capture_dataset.py \
  --ids data/full_capture_flux_v1/all_ids.txt \
  --run-root "$RUN_ROOT"
