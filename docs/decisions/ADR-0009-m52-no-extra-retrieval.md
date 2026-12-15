# ADR-0009: No extra retrieval step; keep plain RAG with abstention

Status: Accepted (2026-12-15). Evidence: [`results/m52_search.json`](../../results/m52_search.json),
[M5.2 report](../reports/v0.7.0.md). Rules: [`docs/protocols/m52_search.md`](../protocols/m52_search.md).

## Context
In M5.1 the agent never searched, so ADR-0008 could not say whether extra retrieval helps. M5.2 tested
two variants against P1, under rules merged before the run:
- A2: a forced search with a model-written query, then an answer from 6 passages;
- A3: the M5.1 agent started from the top-1 passage.

It also ran a control, C6: P1 reading the top-6.

## Decision
P1 stays the answering configuration (ADR-0008): Qwen3.5-9B in 4-bit, reading the hybrid top-3 with the
abstention instruction, one LLM call per question. No extra retrieval step and no agent.

Evidence, from `results/m52_search.json`:
- **Selection on validation:** A2 beats A3 (A3 - A2 = -0.034 [-0.063, -0.005]).
- **Held-out, A2 vs P1:** +0.002 [-0.012, +0.015], a tie. A2's p50 latency is 3.18 times P1's, over the
  2x limit.
- **Gold passage shown:** A2's search raises it from 86.9% to 89.8% on validation, but the answers do not
  improve. C6, with no extra call, shows the gold passage more often (92.1%).
- **A3:** it never searched (0 of 900) and lost 0.037 overall F1 against P1.

## Consequences
- **No search tool.** The serving system (M6) needs no search tool and no LLM call to write queries.
- **More passages are a separate question.** If more passages are wanted, the cheaper candidate is P1
  over a larger top-k (C6: +0.012, CI includes 0). That needs its own protocol; it is not adopted here.
- **Limited scope.** This rejects one query-writing design. A better query prompt was not tested.
