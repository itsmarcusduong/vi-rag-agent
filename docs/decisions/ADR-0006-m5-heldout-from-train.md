# ADR-0006: M5 answer evaluation uses held-out train articles, not the test split

Status: Accepted (2026-12-02). Amends `docs/protocols/m5_generation.md` (Amendment 1) and narrows ADR-0001
for answer-level metrics.

## Context
ADR-0001 reserves the test split for the final, once-only evaluation. For retrieval this works, because the
gold label is the passage a question was written on. For answer generation it does not: the Hugging Face
mirror `taidng/UIT-ViQuAD2.0` publishes the test split without answers (`answers` null, every
`is_impossible` false; checked on the dataset viewer on 2026-12-02). The first M5 run therefore stopped at
the test stage with an empty sample. Options considered:
1. Held-out articles from train (chosen).
2. Split validation by passage into a selection half and a test half: smaller samples on both sides.
3. Request the labelled test set from the dataset authors: slow, license not verified.

## Decision
Answer-level metrics (EM, F1) are reported on validation (selection) and on a held-out sample of train
questions from articles that share no passage with validation or test (decision). Retrieval metrics keep
using the test split as before.

## Consequences
- Nothing may be fitted or tuned on train questions while this held-out set is in use; fine-tuning on
  train (a later milestone) needs a new split and a new ADR.
- Held-out train questions follow the train distribution, which may differ from the test split; this is
  stated in the M5 report.
- Possible pre-training contamination of the LLMs with ViQuAD applies equally to all splits; not verified.
- The test split's answerability flags are not usable (already noted in `docs/EVALUATION.md`).
