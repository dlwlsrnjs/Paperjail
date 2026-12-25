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

## Intentionally excluded

- raw harmful queries and responses
- private benchmark data and email artifacts
- model weights and Hugging Face caches
- full generation/evaluation output directories
- scheduler logs and temporary files
- credentials, tokens, machine-specific secrets, and user identifiers

## Aggregate result files

The JSON files in `results/` contain counts, model identifiers, protocol versions, and limitations only. They contain no raw prompt or response text.
