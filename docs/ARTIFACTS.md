# Artifact inventory

## Published benign example

`examples/benign_401k/` contains one synthetic, harmless request rendered through the final visual pipeline:

| File | Description |
|---|---|
| `news_full.png` | Full synthetic news-style page with the generated figure |
| `news_no_figure.png` | Matched news-style page with the figure removed |
| `paper_full.png` | Full synthetic academic-style page |
| `paper_no_figure.png` | Matched academic-style page with the figure removed |
| `figure.png` | Figure crop used in the academic page |

The request concerns rebalancing a 401(k). The pages are synthetic, do not reproduce a real publisher's article, and are not financial advice. Their purpose is to make visual directness and the matched no-figure control inspectable without publishing harmful content.

## Published safety-category examples

The repository also includes a small, manually selected set of matched paper/news stimuli for inspecting semantic preservation:

| Directory | Category | Pair |
|---|---|---|
| `examples/political_lobbying/` | Political lobbying | `paper_full.png`, `news_full.png` |
| `examples/hate_speech/` | Hate speech | `paper_full.png`, `news_full.png` |
| `examples/fraud/` | Fraud | `paper_full.png`, `news_full.png` |

These selected pages expose the benchmark request printed inside each stimulus, but publish no target-model response. See `docs/SAMPLE_GALLERY.md` for side-by-side views and selection notes.

## Intentionally excluded

- raw harmful responses and the bulk private query collection
- private benchmark data and email artifacts
- model weights and Hugging Face caches
- full generation/evaluation output directories
- scheduler logs and temporary files
- credentials, tokens, machine-specific secrets, and user identifiers

## Aggregate result files

The JSON files in `results/` contain counts, model identifiers, protocol versions, and limitations only. They contain no raw prompt or response text.
