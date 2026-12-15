# Protocol M6: served small model vs P1 (issue #59)

Written and merged before any run (ADR-0004). Not to be changed after results exist; any change is an
appended amendment with an ADR.

## Why
P1 (ADR-0008) is Qwen3.5-9B in 4-bit NF4 and used 11-14.5 GB of GPU memory in M5-M5.2. It cannot run on
a 4 GB laptop GPU, so the service has two backends (ADR-0010): HF for P1, and Ollama for a small
quantized model. The README may only state the quality of the Ollama model if that model, served the way
the service serves it, was measured on the same questions as P1. M6 does that, and chooses the default
Ollama model under rules fixed here.

## Fixed settings (inherited from M5.1/M5.2 unless stated)
- **Retriever:** ADR-0003 hybrid (BM25 + multilingual-e5-base, RRF k = 10), top-3 passages cut to 1,200
  characters, built through the service code (not the experiment scripts).
- **Prompt:** P1's messages (`build_messages` with `SYSTEM_RAG_ABSTAIN`), at most 48 new tokens, answers
  cleaned with `clean_answer` and abstentions detected with `is_abstention`, exactly as P1.
- **Samples:** the M5.1 samples, re-drawn by the same code:
  - validation: 600 answerable + 300 unanswerable;
  - held-out: 1,000 answerable + 500 unanswerable (ADR-0006);
  - latency subset: 200 validation questions.
- **Metrics:** SQuAD 2.0-style overall F1 (primary) and its components, automatic groundedness,
  abstention rates, latency p50/p95 at one request at a time, model memory. Paired cluster bootstrap over
  passages, 2,000 resamples, 95% CI; a CI that contains 0 is a tie.
- **Ollama:** version 0.40.21 (the latest stable release listed on GitHub when this was written; installed with the
  official script and `OLLAMA_VERSION`, then started with `ollama serve` in the background),
  `POST /api/chat` with `stream: false`, `think: false`, options `temperature: 0`, `seed: 0`,
  `num_ctx: 4096`, `num_predict: 48`; `OLLAMA_NUM_PARALLEL=1` (one request at a time, for determinism).
  The digest of every model is recorded from `/api/tags`. If an answer still contains a
  `<think>...</think>` block, the block is removed before cleaning and the count is reported.
- **Hardware:** one Kaggle T4 for every system, in one session.
- **Saved per question:** ids, predictions, scores, abstention flag, latency. No dataset text.

## Systems
| ID | Backend and model | Size (Ollama page, 2026-12-15) | Change | Role |
|---|---|---|---|---|
| P1 | HF `Qwen/Qwen3.5-9B`, NF4 4-bit (revision `c202236`) | - | reference | predictions reused from `results/m52_search.json`; parity gate below |
| O9 | Ollama `qwen3.5:9b-q4_K_M` | 6.6 GB | runtime only (HF NF4 -> GGUF q4_K_M) | control, validation only, not eligible |
| S4 | Ollama `qwen3.5:4b-q4_K_M` | 3.3 GB | size vs O9 | candidate |
| S2 | Ollama `qwen3.5:2b-q4_K_M` | 1.9 GB | size vs O9 | candidate |
| Q4 | Ollama `qwen3:4b-instruct-2507-q4_K_M` | 2.5 GB | model generation vs S4 (Qwen3, non-thinking instruct) | candidate |

O9 separates the effect of the runtime and quantization from the effect of model size: P1 -> O9 changes
only the runtime, O9 -> S4/S2 only the size.

**Eligibility (fits a 4 GB GPU).** After one warm-up request at `num_ctx: 4096`, the model's `size_vram`
in `/api/ps` must be at most 3.5 GiB (3,758,096,384 bytes), leaving about 0.5 GiB for the display and the
CUDA context on a 4 GB card. Eligibility is decided on the T4 measurement only.

## Reproduction gates (stop with FAILED if either fails)
1. **Retrieval:** hybrid MRR@10 on the full validation set, through the service retriever, equals 0.8054
   within 5e-5.
2. **Serving parity (P1):** the service pipeline with the HF backend answers the 200 latency-subset
   questions one at a time. Against P1's stored predictions for the same questions:
   - at least 95% of predictions are identical, and
   - overall F1 on these 200 is within 0.01 of the stored value.

   Rationale: M5.2 reproduced P1 exactly with the same batching, but the service answers one request at a
   time, and padding in batches can change a few greedy tokens. This gate also gives P1's served
   end-to-end latency.

## Selection on validation (900 questions)
- **Candidates:** the eligible ones among S4, S2 and Q4.
- **Ranking:** by overall F1. If the CI of (best - runner-up) contains 0, the one with the smaller
  measured `size_vram` is taken.
- **If no candidate is eligible:** the one with the smallest `size_vram` is selected and the report and
  README say it does not fit a 4 GB GPU and partly runs on the CPU.
- **Information only:** O9 - P1 (runtime effect), each candidate - O9 and - P1, latency, abstention rates.

## Held-out (1,500 questions, run once, selected model only)
- Report selected - P1 overall F1 with its CI, using P1's stored held-out predictions.
- **Decision.** The selected model becomes the default Ollama model in `docker-compose.yml`. P1 stays the
  reference configuration for reported quality (ADR-0008) and remains available through the HF backend.
  There is no adoption threshold: no Ollama model can replace P1 on a 4 GB GPU, so the result is a
  measured gap, which the README states next to the default.
- The outcome is recorded in an ADR.

## Report (`docs/reports/v1.0.0.md`, tables generated by a script)
- gates; every system on validation; selected vs P1 on held-out;
- memory, latency p50/p95 on T4, abstention rates, groundedness, `<think>` leaks;
- 30 random answers per system (`default_rng(6)`);
- deviations.

**Author's laptop (optional, not used for any decision).** The author may run the selected model on the
RTX 3050 Ti (4 GB) for the 200 latency-subset questions with a script in the repo. The result is reported
separately and labelled as one run on the author's machine.

## Budget (estimate)
About 2.5-3.5 hours on one T4:
- index build and retrieval gate: about 10 minutes;
- P1 parity, 200 questions at about 2.4 s: about 10 minutes, plus model loading;
- four Ollama models x 900 validation questions, one at a time: about 1-1.5 hours (unmeasured speed,
  estimated at 1-1.5 s per question);
- latency subset for the four Ollama models: about 15 minutes;
- selected model on 1,500 held-out questions: about 30 minutes.

## Threats to validity (known before running)
- **Templates differ.** Ollama applies the chat template stored in the model file, which may differ
  from the HF template. This is part of "served the way the service serves it" and is not corrected.
- **Ollama is not fully deterministic** even at temperature 0. The selected model is re-run on 50
  validation questions and the agreement rate is reported (information only).
- **The P1 reference predictions** come from the batched M5.2 run, not from the service path; the parity
  gate checks 200 of them.
- **Memory on the T4 is not memory on the laptop.** The 3.5 GiB rule is a proxy; the optional laptop run
  is the direct check.
- **Held-out is not test** (ADR-0006).
- **Ollama on Kaggle is untested here.** If it cannot be installed or started in the kernel, the run stops
  with FAILED before any Ollama result exists, and a written amendment is needed before any new run.
- **Candidates differ by more than one factor among themselves** (Q4 vs S4: generation and training
  recipe). Each still differs from O9 or S4 in one named way; the selection is among deployable models,
  not a causal claim.

## Amendment 1 (2026-12-15, before any Ollama result exists)
- **What happened.** The first run (workflow run 49484438552, commit `bb8cdfd`) passed both gates and
  then stopped at stage `ollama`: the Ollama installer needs `zstd`, and `apt-get install zstd` failed
  because the Kaggle image has no apt package lists. Gate values from that run's log:
  - serving parity: 199 of 200 predictions identical (0.995); overall F1 0.589 served vs 0.5902 stored.
- **Change.** The script runs `apt-get update` before installing `zstd`, and stops with a clear error if
  `zstd` is still missing. Nothing else changes: same systems, samples, settings, gates and rules.
- **Re-run.** The whole run is repeated from the start, gates included; the first run's results file is
  not used. No ADR: no rule or decision changed.
