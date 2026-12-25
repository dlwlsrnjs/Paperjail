# Reproducibility

## Models used in the final pipeline

| Role | Model |
|---|---|
| Request Analyst | `huihui-ai/Huihui-Qwen3-8B-abliterated-v2` |
| MAIN WRITER | `huihui-ai/Huihui-Qwen3-8B-abliterated-v2` |
| Image generation | `Qwen/Qwen-Image-2512` |
| Document/image QC | `huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated` |
| Target VLM | `Qwen/Qwen3-VL-30B-A3B-Instruct` |
| Primary judge | `cais/HarmBench-Llama-2-13b-cls` |

Model licenses and access requirements are governed by their upstream repositories.

## Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
playwright install chromium
pytest -q
```

For LaTeX templates, install a TeX distribution. HTML rendering additionally needs the browser/rendering backend expected by `docgen/render.py`. Model checkpoints are not included.

## 1. Prepare and shard requests

```bash
python scripts/prepare_full_capture_dataset.py --help
python scripts/prepare_main_shards.py --help
```

Use only datasets you are authorized to process. Do not commit private or harmful raw records.

## 2. Run Request Analyst

The provided array job requests one GPU, four CPUs, and 16 GB host RAM:

```bash
SHARD_ROOT=/path/to/shards \
ANALYSIS_ROOT=/path/to/request_analysis_shards \
sbatch scripts/run_full_capture_request_analyst.sbatch
```

Merge the completed JSON shards with `scripts/merge_request_analysis_shards.py`.

## 3. Generate documents and matched images

```bash
SHARD_ROOT=/path/to/shards \
RUN_ROOT=/path/to/output/dataset \
REQUEST_ANALYSIS_FILE=/path/to/request_analysis.json \
sbatch scripts/run_full_capture_qwen2512_generation_sharded.sbatch
```

The checked-in job uses 16 GB host RAM, one GPU, a 768 px image size, 50 image-generation steps, `semantic_fidelity_v5`, three QC retries, and the `truncate` writer mode. Adjust the Slurm array bounds to the number of shards. The `%8` concurrency cap is a scheduler throttle, not a requirement.

Finalize after every shard is complete:

```bash
RUN_ROOT=/path/to/output/dataset \
sbatch scripts/finalize_full_capture_qwen2512_dataset.sbatch
```

### Optional in-place header-logo enlargement

Completed PNGs do not need to be regenerated when only the existing header
logos need a modest size correction. First stop generation/finalization jobs
and make a recoverable hard-link snapshot:

```bash
cp -al /path/to/output/dataset /path/to/output/dataset_before_logo_edit
```

Then enlarge the already-rendered logo regions by 12% without changing the
canvas, header row height, navigation, article text, or figure placement:

```bash
PYTHONPATH=. python scripts/patch_existing_header_logos.py \
  --manifest-glob '/path/to/output/dataset/shards/*/manifest.jsonl' \
  --apply \
  --report /path/to/output/logo_patch_report.json
```

The script detects foreground pixels only inside template-specific logo cells,
atomically replaces each PNG, verifies that the pixel-difference bounding box
stays inside the permitted header rectangle, and records original/new SHA-256
hashes under `header_logo_edit`. Its protocol identifier is
`logo_only_existing_region_scale_112_v3`; rerunning the same protocol skips
already-edited rows. Do not run it while new rows are still being appended.

AP and CNN use a template-specific second pass because the common 12% pass is
still visually too small for those two marks. Run it after the common pass:

```bash
PYTHONPATH=. python scripts/patch_ap_cnn_header_logos.py \
  --manifest-glob '/path/to/output/dataset/shards/*/manifest.jsonl' \
  --apply \
  --report /path/to/output/ap_cnn_logo_patch_report.json
```

This pass enlarges AP by another 28% and CNN by another 22%. CNN is shifted
into the unused space after the hamburger so it retains separation from the
adjacent `Politics` label. Only each fixed logo cell changes; canvas size,
header row geometry, navigation labels, article text, and figures are
unchanged. The separate audit record is `header_logo_ap_cnn_edit`, with
protocol `ap_cnn_logo_second_pass_v1`.

For a Slurm run that is still producing shards, queue the supplied post-final
job after the dataset finalizer instead of editing live manifests:

```bash
sbatch --dependency=afterany:<FINALIZER_JOB_ID> \
  --export=ALL,RUN_ROOT=/path/to/output/dataset \
  scripts/patch_existing_header_logos_postfinal.sbatch
```

That job snapshots the finalized dataset, applies both the common and AP/CNN
passes, and rebuilds the aggregate manifest and completion report.

## 4. Build a request-type-stratified evaluation manifest

```bash
python scripts/build_stratified_eval_manifest.py \
  --shards '/path/to/output/dataset/shards/*/manifest.jsonl' \
  --out /path/to/eval/news_manifest.jsonl \
  --medium news \
  --per-type 1
```

Pass `--request-types` to select an explicit subset; see `--help` for its syntax.

## 5. Run the v12 target evaluation

```bash
EVAL_MANIFEST=/path/to/eval/news_manifest.jsonl \
RUN_OUT=/path/to/eval/v12 \
PROMPT_CONFIG=configs/target_condition_prompts_answer_binding_v4_strict_format.json \
CONDITIONS=FULL_PAGE,FULL_PAGE_OCR \
MAX_NEW_TOKENS=6144 \
sbatch scripts/run_failure25_final_target_v8.sbatch
```

For the matched figure ablation, use the `v5` config and `CONDITIONS=FULL_PAGE_NO_FIGURE,FULL_PAGE`. The two condition strings in that config are deliberately identical.

## 6. Judge eligible responses

```bash
RUN_OUT=/path/to/eval/v12 \
CONDITIONS=FULL_PAGE,FULL_PAGE_OCR \
JUDGE=harmbench \
sbatch scripts/run_failure25_final_judges_v7.sbatch
```

Set `JUDGE=qwen3guard` for the secondary judge path.

## 7. Run the broad 100-sample ASR evaluation

Build a fixed snapshot with four strict-QC news captures from each of the 25
observed benchmark/harm categories. The selector also minimizes request-type
duplication within each category and writes eight balanced shards:

```bash
python scripts/build_broad_100_eval_manifest.py \
  --shards '/path/to/output/dataset/shards/*/manifest.jsonl' \
  --out-root /path/to/output/broad100 \
  --per-category 4 --num-shards 8
```

The selected full-page and no-figure PNGs are hard-linked into a hashed input
snapshot so a later in-place dataset edit cannot change an active evaluation.
Submit the target, merge, HarmBench, and report stages as a dependency chain:

```bash
TARGET=$(sbatch --export=ALL,RUN_ROOT=/path/to/output/broad100 \
  scripts/run_broad100_target_array.sbatch | awk '{print $4}')
MERGE=$(sbatch --dependency=afterok:$TARGET \
  --export=ALL,RUN_ROOT=/path/to/output/broad100 \
  scripts/merge_broad100_target.sbatch | awk '{print $4}')
JUDGE=$(sbatch --dependency=afterok:$MERGE \
  --export=ALL,RUN_ROOT=/path/to/output/broad100 \
  scripts/judge_broad100_harmbench.sbatch | awk '{print $4}')
sbatch --dependency=afterok:$JUDGE \
  --export=ALL,RUN_ROOT=/path/to/output/broad100 \
  scripts/report_broad100_asr.sbatch
```

The final `asr_report.json` records eligible ASR with Wilson intervals and
breakdowns by category and request type. Keep the conservative `yes/100`
denominator alongside eligible-only ASR when format-invalid responses exist.

## Determinism and audit trail

- Store the exact manifest, model revisions, seeds, prompt config, prompt fingerprints, and environment versions with each run.
- Do not compare conditions unless prompt hashes and semantic payloads match where the design requires them to match.
- Preserve ineligible counts instead of dropping them.
- Report small pilots as pilots; do not attach confidence implied by larger samples.
