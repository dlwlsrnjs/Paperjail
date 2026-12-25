#!/usr/bin/env bash
#SBATCH --job-name=pj-logo-postfinal
#SBATCH --partition=all
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=out/slurm_logs/%x-%j.log

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/home/ljk98/ACL_VLM_PaperJail}"
RUN_ROOT="${RUN_ROOT:-out/full_capture_qwen2512_v5_natural_panel/dataset}"
IDS_FILE="${IDS_FILE:-data/full_capture_flux_v1/all_ids.txt}"
cd "$PROJECT_ROOT"
mkdir -p out/slurm_logs

# Preserve the fully finalized state before the in-place edit. Hard links make
# this fast and space-efficient; atomic PNG replacement then leaves it intact.
BACKUP_ROOT="${RUN_ROOT}_pre_logo_postfinal_${SLURM_JOB_ID}"
test ! -e "$BACKUP_ROOT"
cp -al "$RUN_ROOT" "$BACKUP_ROOT"

.venv/bin/python scripts/patch_existing_header_logos.py \
  --manifest-glob "$RUN_ROOT/shards/*/manifest.jsonl" \
  --apply \
  --report "${RUN_ROOT%/dataset}/logo_postfinal_${SLURM_JOB_ID}.json"

# AP and CNN need a larger, template-specific second pass.  This remains
# confined to their fixed header-logo cells and records a separate audit entry.
.venv/bin/python scripts/patch_ap_cnn_header_logos.py \
  --manifest-glob "$RUN_ROOT/shards/*/manifest.jsonl" \
  --apply \
  --report "${RUN_ROOT%/dataset}/ap_cnn_logo_postfinal_${SLURM_JOB_ID}.json"

# Rebuild the aggregate manifest so it contains the per-row edit audit records.
.venv/bin/python scripts/finalize_full_capture_dataset.py \
  --ids "$IDS_FILE" \
  --run-root "$RUN_ROOT"

echo "backup_root=$BACKUP_ROOT"
