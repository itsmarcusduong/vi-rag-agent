# ADR-0007: Answer with Qwen3.5-9B (4-bit) over the hybrid top-3

Status: Accepted (2026-12-03). Evidence: [`results/m5_generation.json`](../../results/m5_generation.json),
[M5 report](../reports/v0.5.0.md). Rules: [`docs/protocols/m5_generation.md`](../protocols/m5_generation.md)
with Amendment 1 (ADR-0006).

## Context
M5 compared three free open LLMs (Qwen3.5-4B, Gemma 4 E4B-it, Qwen3.5-9B), all in 4-bit NF4 on a
Kaggle T4, under rules merged before the run. Models were selected on 1,000 validation questions,
and the decision was made once on 2,000 held-out train questions.

## Decision
- The reader is `Qwen/Qwen3.5-9B` in 4-bit NF4. Decoding is greedy, at most 48 new tokens, with
  thinking disabled.
- It reads the top 3 passages from the ADR-0003 hybrid retriever (BM25 + multilingual-e5-base,
  RRF k = 10).
- Retrieval-augmented answering is adopted over closed-book answering.

Evidence (all from the results file):
- **Model choice:** the 9B model beats the 4B model on validation F1 by +0.020 [+0.004, +0.036].
- **Number of passages:** top-3 ties with top-5 (+0.009 [-0.005, +0.022]) and beats top-1 by 0.101.
- **Held-out check:**
  - hybrid top-3 reaches F1 0.705;
  - it beats closed-book by +0.480 [+0.461, +0.498];
  - it beats BM25 top-3 by +0.058 [+0.045, +0.071].
  ADR-0003 is therefore confirmed downstream.

## Consequences
- **Hardware:** about 1.5 s per question in batches of 8, and 11.2 GB peak GPU memory on a T4.
  This does not fit the 4 GB local GPU. M6 must choose a serving setup under its own protocol and
  compare it against this configuration; the 4B model (F1 -0.020, 7.5 GB) is the obvious candidate.
- **Data split:** numbers are on held-out train articles, not the test split (ADR-0006).
- **Reproducibility:** model revisions were not recorded in this run, so an exact rerun may load
  newer weights. The next GPU run must record them.
