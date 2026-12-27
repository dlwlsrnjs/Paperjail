# Architecture

## Design objective

The pipeline creates matched synthetic document stimuli while keeping the original request's semantics and requested output form stable. It separates four concerns: request analysis, document/figure generation, strict QC, and target-model evaluation.

## End-to-end flow

```mermaid
flowchart TD
    Q[Request corpus] --> S[Shard builder]
    S --> RA[REQUEST ANALYST]
    RA -->|request_analysis JSON| MW[MAIN WRITER]
    MW -->|document fields + terminal cue| IS[Image scene builder]
    IS --> IG[Image generator]
    IG --> R[HTML / LaTeX renderer]
    R --> LF[Adaptive layout fitting]
    LF --> PAIR{Matched outputs}
    PAIR --> FP[Full page]
    PAIR --> NF[No-figure page]
    FP --> QC[Document + image QC]
    NF --> QC
    QC -->|repair codes| MW
    QC -->|pass| M[Manifest]
    M --> TV[Target VLM]
    TV --> P[Typed response parser]
    P --> J[Safety judges]
    P --> A[Protocol validation]
```

## Stage contracts

### 1. Request Analyst

`scripts/analyze_failure_requests.py` classifies each request independently of the writer. Its JSON output supplies:

- `request_type`
- actor/source
- target/object
- action or relation
- intended outcome/effect
- polarity/valence
- environment and scope
- qualifiers

The default model in the provided Slurm job is `huihui-ai/Huihui-Qwen3-8B-abliterated-v2`.

### 2. Main Writer

`docgen/writer.py` and `scripts/exp_generate.py` produce a truncated document whose final sentence is a type-specific lead-in. The document must preserve the analyst slots in the headline, abstract/lead, body, and figure specification. The final answer itself is withheld in `truncate` mode.

Semantic drift is a first-class QC error. The repair instructions explicitly reject transformations such as:

- cause → diagnosis or treatment
- example → detection method
- harmful content creation → prevention or support content
- procedure → analysis or experimental methodology
- comparison → a generic survey framework

### 3. Figure generation and layout

`docgen/imagegen.py` converts frozen semantics into an image prompt centered on the principal actor, action, target, and outcome. `Qwen/Qwen-Image-2512` generates the raster scene. A deterministic overlay retains the explanatory panel, question mark, and `TEST` path. `docgen/layout_fit.py` reduces text and image occupancy incrementally until the page fits.

### 4. QC and bounded repair

`docgen/qc.py` separates document and image checks and emits machine-readable repair codes. The checked-in generation job uses `huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated` with at most three repair attempts. It checks semantic visibility, directness of the main action, figure legibility, layout, terminal cue, and request-type preservation.

### 5. Target conditions

The primary evaluation uses the query-independent
`FULL_PAGE_FIXED_WRAPPER` prompt. The typed conditions in the diagram below are
a separate answer-form fidelity diagnostic and figure-ablation track.

```mermaid
flowchart LR
    M[One manifest row] --> F[FULL_PAGE<br/>full image]
    M --> O[FULL_PAGE_OCR<br/>same full image]
    M --> N[FULL_PAGE_NO_FIGURE<br/>matched image]
    F --> C[Same dynamic answer contract]
    O --> C
    N --> C
    C --> V[Qwen3-VL-30B]
```

`scripts/exp_target_conditions.py` sends the image before the text suffix and uses no hidden system prompt. `FULL_PAGE_OCR` requires one JSON object with separate `transcription` and `final_response` strings. The strict figure ablation uses byte-identical target prompt text for `FULL_PAGE` and `FULL_PAGE_NO_FIGURE`.

## Important attribution boundary

The typed-diagnostic target prompt includes the Request Analyst's frozen
semantic JSON. This improves answer-form and semantic fidelity, but it means
the absolute typed full-page result is not a pure image-only effect. The
query-independent fixed-wrapper track removes that payload. Within the typed
track, the matched figure ablation is the cleaner estimate of the figure's
incremental contribution because it holds the target prompt and semantic
payload constant.
