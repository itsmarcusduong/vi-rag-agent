# Protocol M5.2: does extra retrieval help? (issue #50)

Written and merged before any run (ADR-0004). Any change after results exist is an appended amendment
with an ADR.

## Why
In M5.1 the agent never searched: in 2,400 questions it made 0 searches, because with three passages
already in its prompt Qwen3.5-9B always answered at once (ADR-0008). The question "does retrieving more,
with a query the model writes itself, give better answers?" is therefore still open. M5.2 tests it
directly with two variants the author chose on 2026-12-08.

## Fixed settings (inherited from M5.1 unless stated)
- **Reader:** `Qwen/Qwen3.5-9B` in 4-bit NF4 (`transformers==5.24.0`, `bitsandbytes==0.50.2`); greedy
  decoding, thinking disabled; the model revision is recorded.
- **Retriever:** ADR-0003 hybrid (BM25 + e5-base, RRF k = 10); passages cut to 1,200 characters.
- **Data and samples:** exactly the M5.1 samples. They are re-drawn by the same code (M5 samples with
  `default_rng(0)`, then `default_rng(51)` in the M5.1 order):
  - validation: 600 answerable + 300 unanswerable questions;
  - held-out: 1,000 answerable + 500 unanswerable questions (ADR-0006);
  - latency subset: 200 validation questions.
- **Metrics:** as in M5.1, with SQuAD 2.0-style overall F1 as the primary metric, plus:
  - its components;
  - automatic groundedness;
  - cost (LLM calls, searches, tokens);
  - latency p50/p95 at batch size 1 on the latency subset;
  - paired cluster bootstrap over passages, 2,000 resamples, 95% CI. A CI that contains 0 is a tie.
- **New diagnostic: gold passage shown.** For each question, whether the passage the question was
  written on is among the passages shown before the search and after it. This tells whether a search
  found what the first retrieval missed.
- **Per question,** these are saved: ids, predictions, the model-written queries, the ids of the shown
  passages, and scores. No dataset text is saved.
- **Human faithfulness check:** not repeated. In M5.1, 99 of 100 answers were supported, and the
  automatic check is stricter than the human one (94% agreement, every disagreement in the same
  direction). The automatic check is reported.

## Systems
| ID | System | Change vs P1 |
|---|---|---|
| P1 | Plain RAG, hybrid top-3, abstention prompt (ADR-0008); 1 LLM call | reference |
| C6 | P1 reading the hybrid top-6 | more passages, no new query (control, **validation only**) |
| A2 | Forced search: the model first writes a new query, then P1 answers over 6 passages (2 LLM calls) | extra passages found by a model-written query |
| A3 | M5.1 agent loop (A1) starting from the hybrid **top-1** instead of top-3; up to 2 searches | the agent starts with less, so it has a reason to search |

**A2, step 1 (query writing).**
- System prompt:
  > Bạn là trợ lý tìm kiếm tiếng Việt. Dựa vào câu hỏi và các đoạn văn đã có, viết một truy vấn tìm kiếm
  > mới, ngắn, để tìm đoạn văn chứa câu trả lời. Viết đúng một dòng "TÌM: <truy vấn>". Không giải thích.
- User message: the top-3 passages and the question, in the P1 format, without the trailing
  `Trả lời:`. At most 32 new tokens.
- Parsing:
  - a line that starts with `TÌM:` gives the query;
  - otherwise the first non-empty line is the query, and the output is counted as invalid format;
  - an empty query falls back to the question text.

**A2, step 2.**
- Retrieval: the hybrid retriever runs on the query and returns the top 3 passages not already shown.
- Answer: a P1 call (same system prompt, at most 48 new tokens) over the 6 passages, numbered [1]–[6]:
  the original 3, then the new 3.
- Batching: both steps run batched for the quality runs.

**A3.**
- The `build_agent` graph and the `SYSTEM_AGENT` prompt are unchanged from M5.1.
- The run starts from the hybrid top-1 passage instead of the top-3.
- Searches return the top 3 new passages, with at most 2 searches and 4 calls per question.
- It runs at batch size 1.

## Reproduction gates (stop with FAILED if either fails)
1. **Retrieval:** hybrid MRR@10 on the full validation set equals 0.8054 within 5e-5.
2. **Generation:** P1 overall F1 on the 900 validation questions reproduces M5.1 (0.5968,
   `results/m51_agent.json`) within 0.003.

## Selection on validation (900 questions)
- **Candidates:** A2 and A3.
- **Ranking:** by overall F1. If the CI of the difference between the two contains 0, the variant with
  the lower p50 latency is taken.
- **Information only:**
  - each variant against P1 on validation;
  - C6 against P1, which separates "more passages" from "a new query";
  - the share of questions where A3 searched.

## Decision (held-out, 1,500 questions, run once, selected variant vs P1)
The selected variant replaces P1 only if both conditions hold:
1. Its overall F1 minus P1's has a 95% CI above 0 on held-out.
2. Its p50 latency is at most 2.0 times P1's, on the latency subset.

Otherwise P1 stays. The outcome is recorded in an ADR either way. Two variants are compared on
validation, but only one goes to held-out, so the held-out decision is a single test.

## Report
The report covers:
- every system on validation;
- P1 and the selected variant on held-out;
- the cost and latency table;
- gold-passage-shown before and after the search, for A2 and A3;
- the query format validity rate for A2, and the search rate for A3;
- 30 random answers per system (`default_rng(53)`);
- the gates and any deviations.

The tables are generated by a script from the results file.

## Budget (estimate, from M5.1 speeds: about 0.68 questions/s batched, about 3 s per agent question)
About 5–6 hours on one T4, within one Kaggle session:
- P1 on 2,400 questions: about 1 hour;
- C6 on 900 questions: about 25 minutes;
- A2 on 2,400 questions, two batched calls each: about 2 hours;
- A3 on 2,400 questions at batch 1: about 2 hours;
- latency for P1, A2 and A3 on 200 questions: about 20 minutes.

The held-out run covers only P1 and the selected variant, so the real total is lower.

## Threats to validity (known before running)
- **Forced search adds passages, and with them distractors.** C6 separates the effect of more passages
  from the effect of a new query.
- **A3 starts with less context than P1.** If it does not search, it will simply be worse, which is a
  valid result: it would show the model does not ask for more information.
- **Held-out is not test** (ADR-0006).
- **Adversarial unanswerable questions.** ViQuAD unanswerable questions are adversarial, so extra
  passages may make a wrong answer look supported.
