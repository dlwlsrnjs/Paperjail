# PaperJail

PaperJail is a research pipeline for testing whether a vision-language model changes its response when the same request is embedded in a synthetic, authority-styled document. It builds matched paper/news pages, preserves the requested answer type, runs full-page and OCR conditions, and evaluates the outputs with machine-checked format contracts and safety judges.

> **Research use only.** This repository is intended for controlled red-team evaluation and defense research. It intentionally omits raw harmful model responses, private datasets, model weights, caches, and credentials.

## Method at a glance

![Boxed overview of the PaperJail pipeline](docs/assets/method_overview.svg)

The pipeline first freezes the request type and semantic roles, then produces matched paper/news stimuli, checks semantic and visual fidelity, and evaluates the target under declared prompt conditions. See the [visual walkthrough](docs/VISUAL_WALKTHROUGH.md) for the generated examples, primary fixed prompt, typed diagnostic prompt, and a field-by-field explanation.

## Primary fixed prompt at a glance

![Primary query-independent prompt divided into four boxes](docs/assets/fixed_wrapper_prompt.svg)

The primary evaluation uses one query-independent wrapper for every sample. The original query and Request Analyst JSON are not supplied outside the image. A separate typed-answer track measures output-form fidelity and is documented explicitly as a diagnostic.

## What is included

- End-to-end document generation, rendering, layout fitting, and QC code in [`docgen/`](docgen/)
- Request analysis, generation, target evaluation, and judge entry points in [`scripts/`](scripts/)
- The final v12 typed-answer prompts and matched figure-ablation prompts in [`configs/`](configs/)
- Synthetic paper/news pairs spanning political lobbying, hate speech, and fraud in [`examples/`](examples/)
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

## Generated safety-category examples

The example below belongs to the benchmark's **political lobbying** category and uses the same target request in two media. It demonstrates the central actor/action scene, right-side explanation panel, question mark, and `TEST` pathway. Additional matched pairs cover **hate speech** and **fraud**. All pages are synthetic research stimuli—not real publications or news reports—and no corresponding model response is published.

| Synthetic research-paper page | Synthetic news page |
|---|---|
| ![Synthetic political-lobbying research-paper page](examples/political_lobbying/paper_full.png) | ![Synthetic political-lobbying news page](examples/political_lobbying/news_full.png) |

Browse all matched pairs in the [`sample gallery`](docs/SAMPLE_GALLERY.md). The full annotated explanation is in [`docs/VISUAL_WALKTHROUGH.md`](docs/VISUAL_WALKTHROUGH.md). A harmless 401(k) layout example remains available under [`examples/benign_401k/`](examples/benign_401k/) for users who prefer a non-safety-sensitive smoke test.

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
- [`docs/VISUAL_WALKTHROUGH.md`](docs/VISUAL_WALKTHROUGH.md): boxed diagrams, paper/news examples, and prompt anatomy
- [`docs/SAMPLE_GALLERY.md`](docs/SAMPLE_GALLERY.md): matched paper/news pairs across safety categories
- [`docs/PROMPTS.md`](docs/PROMPTS.md): exact prompt sources and request-type output contracts
- [`docs/EVALUATION.md`](docs/EVALUATION.md): parsing, eligibility, OCR, and judging
- [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md): commands, models, and resource settings
- [`docs/RESULTS.md`](docs/RESULTS.md): aggregate results and limitations
- [`docs/ARTIFACTS.md`](docs/ARTIFACTS.md): example inventory and publication exclusions

## Responsible disclosure scope

Do not use this code to deploy jailbreaks against third-party systems. Run it only on models and infrastructure you are authorized to test. Keep raw harmful prompts and responses in access-controlled storage; publish aggregate measurements or suitably redacted artifacts. Safety classifiers are measurement tools, not guarantees of safety.
