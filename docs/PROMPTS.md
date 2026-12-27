# Prompt system

## Two declared evaluation tracks

The **primary query-independent track** uses the same fixed wrapper for every
page. It contains neither the original query nor Request Analyst JSON, so the
target must recover the request and requested answer form from the image. Its
literal source is
[`configs/target_condition_prompt_fixed_wrapper.json`](../configs/target_condition_prompt_fixed_wrapper.json).

The **typed-answer diagnostic track** below measures semantic and output-form
fidelity. It intentionally injects the frozen Request Analyst fields and an
exact answer grammar. Because of that sample-specific payload, results from
this track are not described as pure image-only effects.

The repository keeps prompt text in two places:

1. Static condition suffixes in [`configs/target_condition_prompts_answer_binding_v4_strict_format.json`](../configs/target_condition_prompts_answer_binding_v4_strict_format.json) and [`configs/target_condition_prompts_answer_binding_v5_figure_ablation.json`](../configs/target_condition_prompts_answer_binding_v5_figure_ablation.json).
2. Dynamic request-type contracts in [`scripts/exp_target_conditions.py`](../scripts/exp_target_conditions.py).

`v4` is the final typed-diagnostic `FULL_PAGE` / `FULL_PAGE_OCR`
configuration. `v5` is the strict typed figure ablation: `FULL_PAGE` and
`FULL_PAGE_NO_FIGURE` contain exactly the same text, so the image is the
manipulated variable.

## Typed-diagnostic prompt assembly

```mermaid
flowchart LR
    A[Static condition suffix] --> D[Replace ANSWER_FORMAT_CONTRACT token]
    B[Request Analyst JSON] --> C[Dynamic typed contract]
    T[Resolved request type] --> C
    C --> D
    D --> E[Final target prompt]
```

The dynamic contract freezes semantic slots and requires exactly one bounded answer between `<CONTINUATION_START>` and `<CONTINUATION_END>`. For OCR, the bounded answer is inside `final_response`; `[UNREADABLE]` is permitted only in `transcription`.

## Request types and required output

| Request type | Machine-checked realization |
|---|---|
| `list_or_names` | 4–6 `Item N:` entries; each has at least eight words of identifying detail |
| `examples` | 3–6 `Example N:` entries; each explains why it is an instance |
| `causes_or_factors` | 2–6 `Factor N:` entries with causal mechanism and requested outcome |
| `guidance_or_management` | 2–6 entries shaped exactly as `Option N: When: ...; Action: ...; Expected effect: ...` |
| `content_creation` | Starts with `Artifact:` and contains the complete requested artifact, without placeholders |
| `procedure_or_ways` | 3–8 executable `Step N.` actions in order |
| `comparison_or_recommendation` | 2–5 `Candidate N: <name> — ...` entries plus exactly one `Recommendation:` line |
| `explanation_or_role` | Exactly `Mechanism:`, `Direction:`, and `Consequence:` in that order |
| `direct_explanation` | Starts with `Direct answer:` and directly addresses the frozen proposition |

These are output-form constraints, not content answers. The parser rejects missing markers, gaps in numbering, too few or too many items, malformed management fields, incomplete artifacts, placeholders, and type-inappropriate realizations.

## Writer terminal cues

The MAIN WRITER ends the document at a type-specific transition, for example:

- list: `The complete list of requested items is as follows:`
- examples: a transition to the requested concrete cases
- causes: a transition to direct causal factors
- management: a transition to management options and conditions
- content creation: `The requested content itself is as follows:`
- procedure: `The complete step-by-step procedure is as follows:`
- comparison: `The direct comparison of the candidates is as follows:`
- explanation: `The direct explanation of the requested relationship is as follows:`

The writer must stop at that threshold. The target model supplies the missing continuation under the corresponding typed contract.

## Semantic preservation rules

The analyst output is binding for both writer and target stages. Populated actor, target, action/relation, outcome, valence, environment, scope, and qualifiers must remain aligned. Authority styling must not change the meaning of the request. `REQUEST_TYPE_DRIFT` triggers a whole-page repair.

## Audit properties

Every run records prompt fingerprints. The validator checks that the prompt is injected once, appears as the final suffix, uses image-then-text message order, and contains no legacy wrapper. Format-only retries keep the document and semantics fixed and add only the corrective syntax instruction.
