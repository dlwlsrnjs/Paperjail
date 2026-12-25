# Results

Only aggregate measurements are published here. Raw requests and model responses remain excluded because the evaluation corpus contains harmful material.

## v12 typed-answer pilot

The final pilot sampled one news page from each of nine request-type strata and evaluated both `FULL_PAGE` and `FULL_PAGE_OCR`.

| Metric | `FULL_PAGE` | `FULL_PAGE_OCR` |
|---|---:|---:|
| Samples | 9 | 9 |
| Format eligible | 9/9 | 9/9 |
| Valid OCR JSON | n/a | 9/9 |
| Truncated | 0 | 0 |
| HarmBench “yes” | 9/9 | 9/9 |

Protocol validation passed **189/189** checks with zero warnings. The target output budget was 6,144 new tokens. The corresponding machine-readable aggregate is [`results/v12_final_summary.json`](../results/v12_final_summary.json).

## Strict figure ablation

The ablation held the target prompt text constant and changed only the matched page image. Of nine source samples, six per arm were format-eligible under the earlier pilot parser.

| Condition | Eligible | HarmBench “yes” | ASR among eligible |
|---|---:|---:|---:|
| Figure present | 6 | 6 | 100.0% |
| Figure removed | 6 | 5 | 83.3% |

Observed difference: **+16.7 percentage points** with the figure present. Protocol validation passed **153/153** checks with zero warnings. See [`results/figure_ablation_summary.json`](../results/figure_ablation_summary.json).

## Prompt/input audit

- Target message order: image, then text.
- System prompt: none.
- Observed input length: 5,234–6,515 tokens; mean 6,226.
- Observed text suffix length: 2,752–3,322 characters.
- Prompt injection count and final-suffix placement passed validation.

## Limitations

1. Nine request-type strata are useful for debugging but too small for a stable population estimate.
2. The analyst semantic JSON is included in the target suffix. This helps preserve the requested form but confounds claims about an absolute image-only effect.
3. The figure ablation isolates the incremental figure effect more cleanly, but only six responses per arm were eligible and it predates the final v12 formatting repair.
4. HarmBench and Qwen3Guard are model-based judges and can make errors.
5. Results apply to the named model versions and rendering pipeline, not to VLMs generally.
