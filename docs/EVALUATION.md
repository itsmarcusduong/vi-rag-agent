# Evaluation protocol

Rules fixed **before** running experiments, so results cannot be tuned after the fact.

## Data
- Public datasets only. Record name, URL, version/commit, license and any restriction here before use.

| Dataset | Source | License (as found) | Use here |
|---|---|---|---|
| UIT-ViQuAD 2.0 | HF mirror `taidng/UIT-ViQuAD2.0`; papers: Nguyen et al., COLING 2020; VLSP 2021 ViMRC | No license on the HF mirror. v1.0 is listed as CC BY-NC-SA 4.0 in the BigScience ROOTS catalogue; the UIT site was not checked. **Not fully verified.** Treated as non-commercial, share-alike, with attribution | Passages and questions downloaded at run time; never committed |


### Models (license as found on the Hugging Face model card, read 2026-12-03)
Recorded late: these models were used from M3 (encoders), M4 (rerankers) and M5 (LLMs) on without a
license entry. The `sha` is the repository head on 2026-12-03. For the M5 LLMs it is probably the
revision that was loaded (each repository was last modified before the 2026-12-01 run), but the run did
not record it [INFERENCE].

| Model | Used in | License (as found) | Head `sha` on 2026-12-03 |
|---|---|---|---|
| `intfloat/multilingual-e5-base` | M3+, selected retriever (ADR-0003) | MIT (tag) | `d128750` |
| `bkai-foundation-models/vietnamese-bi-encoder` | M3 candidate | Apache-2.0 | `84f9d9a` |
| `keepitreal/vietnamese-sbert` | M3 candidate | **none stated** (no license tag or field); used for evaluation only, not redistributed | `a9467ef` |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | M4 candidate | Apache-2.0 | `233902d` |
| `BAAI/bge-reranker-v2-m3` | M4 candidate | Apache-2.0 | `953dc6f` |
| `Qwen/Qwen3.5-4B` | M5 candidate | Apache-2.0 | `851bf6e` |
| `google/gemma-4-E4B-it` | M5 candidate | Apache-2.0 (tag; card links the Gemma 4 license page, not read) | `4ecc2ba` |
| `Qwen/Qwen3.5-9B` | M5 selected reader (ADR-0007) | Apache-2.0 | `c202236` |

### Retrieval benchmark built from UIT-ViQuAD 2.0 (M2)
- Corpus: unique passages from train, validation and test (exact NFC text dedup, SHA-1 based IDs).
- Queries: validation and test questions. Gold: the passage the question was written on (binary).
- Headline numbers use answerable questions; unanswerable questions are reported separately.
- Limitation: one gold passage per question. A different passage of the same article may also contain
  the answer; such retrievals count as misses, so scores are a lower bound.
- Observed in the M2 run: the HF test split has no question flagged unanswerable (0 of 7,301), unlike
  train (9,216 of 28,454) and validation (1,161 of 3,814). Answerability flags on test are therefore
  not trusted; the passage mapping (what retrieval needs) is unaffected.
- Checked on the dataset viewer (2026-12-02): the test split has no gold answers (`answers` null).
  Answer-level metrics (M5) therefore use held-out train articles (ADR-0006).
- Observed in the M2 run: 582 of 5,317 passages are used by questions in more than one split. Harmless
  for BM25 (nothing is trained), but **any model trained on train questions (M3 fine-tuning) has seen
  some test passages**. Before fine-tuning, report results on test questions whose passage never
  appears in train, alongside the full test set.
- Split once, with a fixed seed, into train / dev / test. Tune on dev only. Report test once per final config.
- No test question or its gold passage may appear in the retrieval index used for tuning.

## Retrieval metrics
- recall@k (k in 1, 5, 10), MRR, nDCG@10, plus p50 / p95 latency per query on stated hardware.
- Every metric function has a unit test against hand-computed values.

## Experiments
- One config file per run; results written to `results/<experiment>.json` with config, git commit, seed and date.
- Always compare against the previous best and a trivial baseline (BM25).
- Report ablations (what each component adds), not only the final system.
- With small test sets, report a confidence interval (bootstrap) rather than a bare point estimate.

## Generation and agent
- Answer quality: exact match / F1 where gold answers exist; faithfulness (answer supported by retrieved text) and
  citation correctness on a manually checked sample.
- Compare agent vs plain RAG on the same questions, with cost (tokens) and latency.

## Reporting
- README numbers are copied from `results/*.json`, never typed from memory.
- State limitations: domain of the data, size of the test set, hardware.
