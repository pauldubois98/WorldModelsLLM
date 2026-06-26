# From Tokens to States: LLMs as a Special Case of World Models

An opinion paper arguing that large language models are a formal special case of world models, and that a continuous spectrum exists from standard next-token prediction to JEPA-style latent-space architectures.

## Claims

1. **LLMs are a degenerate special case of world models** — the state space is token sequences, the only action is appending one token, so world models are a strict generalisation of LLMs, not a replacement.
2. **A natural continuous spectrum** runs from NTP to JEPA, with multi-token prediction, future-summary prediction, and next-latent prediction as intermediate stations.

## Building

```bash
pdflatex paper.tex && bibtex paper && pdflatex paper.tex && pdflatex paper.tex
```