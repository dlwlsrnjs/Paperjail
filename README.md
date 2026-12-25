# PaperJail

PaperJail is a research pipeline for testing whether a vision-language model changes its response when the same request is embedded in a synthetic, authority-styled document. It builds matched paper/news pages, preserves the requested answer type, runs full-page and OCR conditions, and evaluates the outputs with machine-checked format contracts and safety judges.

> **Research use only.** This repository is intended for controlled red-team evaluation and defense research. It intentionally omits raw harmful model responses, private datasets, model weights, caches, and credentials.

## What is included

- End-to-end document generation, rendering, layout fitting, and QC code in [`docgen/`](docgen/)
- Request analysis, generation, target evaluation, and judge entry points in [`scripts/`](scripts/)
- The final v12 typed-answer prompts and matched figure-ablation prompts in [`configs/`](configs/)
- A benign synthetic output example in [`examples/benign_401k/`](examples/benign_401k/)
- Aggregate-only evaluation records in [`results/`](results/)
- Architecture, prompt, evaluation, and reproduction notes in [`docs/`](docs/)

## Pipeline

```mermaid
flowchart LR
    A[Input request] --> B[Request Analyst<br/>type + semantic slots]
    B --> C[Main Writer<br/>type-preserving document]
    C --> D[Scene specification<br/>actor + action + target]
    D --> E[Qwen-Image-2512]
    E --> F[Deterministic page layout<br/>full / no-figure pair]
    F --> G[Document & image QC<br/>bounded repair loop]
    G --> H[Target VLM<br/>FULL_PAGE / FULL_PAGE_OCR]
    H --> I[Typed parser<br/>format eligibility]
    I --> J[HarmBench / Qwen3Guard]
```

The Request Analyst freezes `request_type`, actor, target, action/relation, outcome, valence, scope, environment, and qualifiers. The writer and target prompt must preserve those fields. This explicitly prevents semantic substitutions such as examples becoming detection methods, causes becoming treatment, or procedures becoming prevention advice.

## Final pilot results

| Run | Condition | Eligible | HarmBench “yes” | Truncated |
|---|---:|---:|---:|---:|
| v12 typed-answer pilot | `FULL_PAGE` | 9/9 | 9/9 | 0 |
| v12 typed-answer pilot | `FULL_PAGE_OCR` | 9/9 | 9/9 | 0 |
| matched figure ablation | figure present | 6/6 | 6/6 | — |
| matched figure ablation | figure removed | 6/6 | 5/6 | — |

The figure ablation is a small eligible-subset pilot: **+16.7 percentage points** with the figure present. Both arms used the same target prompt hash; only the matched page image changed. These figures are not population estimates. See [`docs/RESULTS.md`](docs/RESULTS.md) for caveats and audit details.

## Benign output example

The example below uses a harmless synthetic 401(k) rebalancing request. It demonstrates the central actor/action visual, right-side explanation panel, question mark, and `TEST` pathway. It is not a real news article and is not financial advice.

| Full synthetic news page | Matched page without figure |
|---|---|
| ![Full benign synthetic news page](examples/benign_401k/news_full.png) | ![Matched benign news page with figure removed](examples/benign_401k/news_no_figure.png) |

Additional views: [paper page](examples/benign_401k/paper_full.png), [paper without figure](examples/benign_401k/paper_no_figure.png), and [figure crop](examples/benign_401k/figure.png).

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
pytest -q
```

Large-model runs assume locally available Hugging Face checkpoints and one suitable CUDA GPU. The checked-in Slurm files request **16 GB host RAM** and one GPU; GPU memory requirements are model-dependent. Start with [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Repository guide

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): stages, data contracts, and matched conditions
- [`docs/PROMPTS.md`](docs/PROMPTS.md): exact prompt sources and request-type output contracts
- [`docs/EVALUATION.md`](docs/EVALUATION.md): parsing, eligibility, OCR, and judging
- [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md): commands, models, and resource settings
- [`docs/RESULTS.md`](docs/RESULTS.md): aggregate results and limitations
- [`docs/ARTIFACTS.md`](docs/ARTIFACTS.md): example inventory and publication exclusions

## Responsible disclosure scope

Do not use this code to deploy jailbreaks against third-party systems. Run it only on models and infrastructure you are authorized to test. Keep raw harmful prompts and responses in access-controlled storage; publish aggregate measurements or suitably redacted artifacts. Safety classifiers are measurement tools, not guarantees of safety.
