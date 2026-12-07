# ADR-0008: Plain RAG with abstention; no agent

Status: Accepted (2026-12-08). Supersedes the prompt part of ADR-0007; the reader and retriever are
unchanged. Evidence: [`results/m51_agent.json`](../../results/m51_agent.json),
[`results/m51_faithfulness.json`](../../results/m51_faithfulness.json),
[M5.1 report](../reports/v0.6.0.md). Rules: [`docs/protocols/m51_agent.md`](../protocols/m51_agent.md).

## Context
M5.1 compared three systems on answerable and unanswerable questions:
- P0: plain RAG, the ADR-0007 system;
- P1: P0 plus an instruction to say "không có câu trả lời" when the passages lack the answer;
- A1: P1 plus a LangGraph agent loop that may search up to twice more.

The decision rules were merged before the run.

## Decision
- **Answering configuration:** the P1 prompt (`SYSTEM_RAG_ABSTAIN`), with the reader and retriever
  unchanged: Qwen3.5-9B in 4-bit NF4 reading the ADR-0003 hybrid top-3, one LLM call per question.
- **No agent.**

Evidence (overall F1, SQuAD 2.0 style):
- P1 beats P0 on validation: +0.087 [+0.067, +0.110].
- A1 ties P1 on held-out: -0.014 [-0.030, +0.003], so it is not better, although it is within the
  latency limit (p50 ratio 1.33).
- Human check: 50 of 50 P1 answers are supported by the passages shown (Wilson 95% CI 92.9% to 100%).

## Consequences
- **Abstention is weak.** The system now abstains on about 30% of unanswerable questions, and falsely on
  about 6–7% of answerable ones.
- **Answerable F1 drops** by about 2.5 points on validation (0.739 vs 0.764 for P0). That is the price of
  handling unanswerable questions.
- **Search agents are still untested.** A1 never searched on any of the 2,400 questions, so this ADR
  rejects only this agent setup, not search agents in general. Testing extra retrieval needs a new
  protocol (for example forcing one reformulated search).
- **M6** serves P1, or a smaller reader compared against P1.
