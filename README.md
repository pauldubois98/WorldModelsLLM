# From Tokens to States: LLMs as a Special Case of World Models

An opinion paper arguing that large language models are a formal special case of world models, and that a continuous spectrum exists from standard next-token prediction to JEPA-style latent-space architectures.

## Claims

1. **LLMs are already world models** — a degenerate special case where the state space is token sequences and the only action is appending one token.
2. **World models are a strict generalisation of LLMs**, not a replacement.
3. **A natural continuous spectrum** runs from NTP to JEPA, with multi-token prediction, future-summary prediction, and next-latent prediction as intermediate stations.

## Building

```bash
pdflatex paper.tex && bibtex paper && pdflatex paper.tex && pdflatex paper.tex
```