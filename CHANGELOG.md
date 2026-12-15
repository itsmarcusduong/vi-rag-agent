# Changelog

All notable changes are documented here. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning: [SemVer](https://semver.org/).

## [Unreleased]

## [1.1.0] - 2026-12-16

M7: demo UI. Report: `docs/reports/v1.1.0.md`.

### Added
- Streamlit demo (#66, ADR-0012): an Ask page through the API (answer, abstention, highlighted passages,
  timings) and a Results dashboard read at run time from `results/*.json`; `Dockerfile.demo`, a `demo`
  service in `docker-compose.yml` (port 8501), extra `.[demo]`, and a CI smoke test of the image.
- Demo opened and checked by the author on their own machine (both pages).

## [1.0.0] - 2026-12-16

M6: serving. Report: `docs/reports/v1.0.0.md`. All planned milestones (M1-M6) are done.

### Added
- FastAPI service with Ollama, HF and fake generator backends; Docker image and compose (#61, ADR-0010).
- M6 serving script and Kaggle job `m6_serving` (#62, #63).

### Results
- M6 (#59): `results/m6_serving.json` (Kaggle T4, code `0ae5be7`), all stages OK, both gates passed.
  `qwen3.5:4b-q4_K_M` through Ollama ties P1 on held-out (+0.011 [-0.006, +0.029]) at 2.92 GiB;
  it is the default served model (ADR-0011). Report: `docs/reports/v1.0.0.md`.
- Quick start verified by the author on a Windows laptop (RTX 3050 Ti, 4 GB): the default model fits only
  partly on the GPU there, so answers take seconds (one manual observation, in the report).

### Changed
- Package version set to 1.0.0 (`__version__` had stayed at 0.1.0 since M1); a test now keeps
  `pyproject.toml`, `__version__` and the latest CHANGELOG release in step.
- README: status, Docker quick start (PowerShell example), verified run, limits of the 2018 corpus.

## [0.7.0] - 2026-12-15

M5.2: does extra retrieval help? Report: `docs/reports/v0.7.0.md`.

### Results
- M5.2 (#50): `results/m52_search.json` (Kaggle T4, code `046d850`, revision `c202236`), all stages OK,
  both gates exact, P1 predictions identical to M5.1 on all 2,400 questions. Forced model-written search
  (A2) ties P1 on held-out (+0.002 [-0.012, +0.015]) at 3.2x latency; the agent from the top-1 (A3) never
  searched and lost 0.037 on validation. Report `docs/reports/v0.7.0.md`.

### Decided
- ADR-0009 (#50): no extra retrieval step; P1 kept.

### Added
- `scripts/report_m52.py` prints the M5.2 report and README tables; `tests/test_reports.py` checks them.
- M5.2 protocol `docs/protocols/m52_search.md` (#50): forced model-written search (A2) and the agent
  from the top-1 passage (A3) against plain RAG with abstention (P1), with a top-6 control (C6),
  gold-passage-shown diagnostics and the M5.1 decision rule. Merged before any run.
- M5.2 code (#50): `scripts/run_search.py` (gates: retrieval 0.8054 and P1 = M5.1 on validation;
  C6, A2 with batched query writing, A3 from the top-1; gold-passage-shown, search rate and query
  validity), `SYSTEM_QUERY` and `build_query_messages` in `generation.py`, `parse_query` in `agent.py`,
  and the `m52_search` Kaggle job.

### Changed
- Long runs log their progress (#55): `vi_rag_agent.progress` prints timestamped lines and, at least once a
  minute, done/total, rate and ETA for every generation call, agent loop and latency loop; the M5.1 and
  M5.2 scripts log each stage, the data and model loading and both gate values; the Kaggle kernel runs
  the script with `PYTHONUNBUFFERED=1`, so these lines appear while it runs instead of at exit.
- Generation splits a batch in half and retries when the GPU runs out of memory, and the Kaggle kernel
  sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (#53). The first M5.2 run passed both gates,
  validation and latency, then ran out of memory in the held-out stage (A2 answer over 6 passages).
- `run_agent.load_context` holds the M5.1 data loading and sampling so M5.2 draws exactly the same
  questions (#50).

## [0.6.0] - 2026-12-08

M5.1: agent vs plain RAG. Report: `docs/reports/v0.6.0.md`.

### Results
- M5.1 runs (#44): `results/m51_agent.json` (Kaggle T4, code `85e7ab7`, model revision `c202236`), all
  stages OK, both reproduction gates exact. P1 (plain RAG with abstention) beats P0 by +0.087 overall F1
  on validation; on held-out the agent ties P1 (-0.014 [-0.030, +0.003]) and never searched: not
  adopted. Human blind check (`results/m51_faithfulness.json`): 99 of 100 answers supported. Report
  `docs/reports/v0.6.0.md`.

### Decided
- ADR-0008 (#44): answer with plain RAG plus abstention (P1); agent not adopted.

### Added
- M5.1 protocol `docs/protocols/m51_agent.md` (#44): plain RAG (P0), plain RAG with abstention (P1)
  and a LangGraph agent with up to 2 extra searches (A1); overall F1 with unanswerable questions,
  groundedness, blind human faithfulness check, latency limit 2x. Merged before any run.
- M5.1 code (#44): `agent.py` (LangGraph `StateGraph`: generate -> search -> generate, at most 2
  searches and 4 LLM calls), SQuAD 2.0-style `overall_scores`, `grounded` and `is_abstention` in `qa.py`,
  P1 and agent prompts in `generation.py`, `scripts/run_agent.py` (two reproduction gates, per-question
  predictions saved, model revision read from the HF snapshot path) and the `m51_agent` Kaggle job.
- `scripts/faithfulness_sheet.py` builds the blind M5.1 human-check sheet locally;
  `scripts/faithfulness_score.py` scores it (Wilson CIs, agreement with the automatic check) and writes
  the committed labels file with ids only (#44).
- `scripts/report_m51.py` prints the M5.1 report and README tables; `tests/test_reports.py` checks them.
- `docs/annotations/m51_faithfulness_labels.csv`: the author's blind labels (question id, token, label).

### Changed
- `agent` extra pinned to `langgraph==1.2.25` (#44); `heldout_pool` can return unanswerable questions.
- CI installs the `agent` extra so the agent tests run instead of being skipped (#44).
- `local/` is git-ignored for working files that contain dataset text.

## [0.5.0] - 2026-12-03

M5: answer generation with open LLMs. Report: `docs/reports/v0.5.0.md`.

### Documentation
- Model licenses recorded in `docs/EVALUATION.md` (late, for models used since M3); README architecture
  shows the measured pipeline instead of the original plan.

### Results
- M5 (#29): `results/m5_generation.json` (Kaggle T4, code `765d820`). Qwen3.5-9B (4-bit) on the hybrid
  top-3 is selected on validation (F1 0.762) and, on 2,000 held-out train questions, reaches F1 0.705:
  +0.480 [+0.461, +0.498] over closed-book and +0.058 [+0.045, +0.071] over BM25 top-3. Report
  `docs/reports/v0.5.0.md`.

### Decided
- ADR-0007: answer with Qwen3.5-9B (4-bit) over the hybrid top-3; RAG adopted; ADR-0003 confirmed
  downstream.
- ADR-0006 (#29): the HF test split has no gold answers, so M5 answer metrics use held-out train
  articles that share no passage with validation or test (protocol Amendment 1).

### Added
- `scripts/report_m5.py` prints the M5 report tables from the results file; `tests/test_reports.py`
  checks the report contains them unchanged.
- `kaggle-collect` workflow (#38): hourly, and on demand, commits the output of `kaggle/<job>` kernels
  that completed after the `kaggle` workflow stopped waiting (for example after a manual
  "Save & Run All" on Kaggle). `scripts/kaggle_collect.py` checks that each result's `git_commit` is in
  the branch before copying.
- M5 answer generation pipeline (#29): `qa.py` (SQuAD-style EM/F1 with NFC and syllable tokens),
  `generation.py` (prompts from the protocol, 4-bit `HFGenerator`), gold answers in the benchmark,
  `paired_cluster_difference` (bootstrap over passages), `scripts/run_generation.py` and the
  `m5_generation` Kaggle job.
- `tests/test_readme.py` (#32): fails when the README status misses the latest release, an extra is
  undocumented or a relative link is broken.

### Changed
- `kaggle-collect` runs its tool scripts from `main` (#40): it failed on `kaggle/m5_generation`, which was
  cut before `kaggle_collect.py` existed. Docs note that scheduled runs are best-effort.
- `kaggle` workflow (#38): on a QUEUED timeout, prints the kernel edit URL and the manual steps in the
  log and job summary; full git history checked out for the provenance check.
- `run_generation.py` decides on held-out train articles instead of the answerless test split
  (#29, ADR-0006): `heldout_pool`, pool counts in the results file, unseen subset dropped.
- Kaggle kernels copy declared outputs even when the script fails (#29); the first M5 run lost its
  stage A/B results this way.
- `run_generation.py` records how many questions have gold answers and stops at load if a sample is
  empty (#29).
- Kaggle workflow prints the last 200 lines of the kernel log (#29), so a failed run can be read
  without downloading the artifact.
- README brought up to date (#32): status, extras, project layout. Rule for when README must change
  added to `CLAUDE.md`, the PR template and the release procedure.

## [0.4.0] - 2026-11-24

M4: cross-encoder reranking. Report: `docs/reports/v0.4.0.md`.

### Results
- English `ms-marco-MiniLM-L6-v2` reranker lowers validation MRR@10 by 0.249; `bge-reranker-v2-m3` raises it by 0.110 but its p95 latency (1,031 ms on a T4) exceeds the 300 ms limit: no reranker adopted (ADR-0005).

### Added
- `scripts/run_rerank.py` (Kaggle job `m4_rerank`, #23): reranking experiment with stage status and reproduction gate; `results/m4_rerank.json`; ADR-0005; report `docs/reports/v0.4.0.md`.
- Kaggle workflow: fail fast when a kernel stays QUEUED; `[kaggle fetch]` commits only download the existing kernel's output (#25).
- `PLAN.md`, `docs/decisions/` (ADR-0001 to ADR-0004), `docs/protocols/`: solo-project workflow with protocols merged before runs (#21).

### Changed
- Branch, commit and PR conventions (ADR-0004); PR template sections: Summary, Changes, Evidence/Checks, Self-review, Limitations.

## [0.3.1] - 2026-11-21

M3.1: ablations of the M3 retrievers. Report: `docs/reports/v0.3.1.md`.

### Added
- `scripts/run_ablation_m3.py` (Kaggle job `m3_ablation`, #18): word segmentation for vietnamese-sbert and an RRF k/weight grid.
- Kaggle workflow: a commit whose message contains the skip marker (see `docs/KAGGLE.md`) does not start a GPU run.

### Changed
- `ENCODERS["vietnamese-sbert"]` now uses word segmentation (M3 results were produced with raw text).

### Results
- Word segmentation lifts vietnamese-sbert validation MRR@10 from 0.420 to 0.510 (still below BM25 0.744).
- RRF k = 10 (equal weights) beats the M3 default k = 60 on test by +0.006 MRR@10 [95% CI +0.004, +0.007]; adopted from M4 on.

## [0.3.0] - 2026-11-21

M3: dense and hybrid retrieval. Report: `docs/reports/v0.3.0.md`.

### Results
- Hybrid BM25 + multilingual-e5-base (RRF): test MRR@10 0.776 vs 0.717 for BM25 (paired ΔMRR +0.059, 95% CI [+0.053, +0.065]); on test questions with passages unseen in train, +0.067 [+0.060, +0.074].
- e5-base alone vs BM25 is inconclusive on validation; both PhoBERT-based encoders trail BM25.

### Added
- `results/repro/m2_bm25_kaggle.json`: M2 re-run on Kaggle via the bridge; all metrics identical to the GitHub Actions run.
- Kaggle bridge: push a `kaggle/<job>` branch and GitHub Actions runs the job on Kaggle at that commit and commits its results (`.github/workflows/kaggle.yml`, `scripts/kaggle_job.py`).
- `vi_rag_agent.dense`: exact cosine search over L2-normalised embeddings (NumPy or FAISS `IndexFlatIP`, identical results incl. ties) and per-model input handling (`ENCODERS`: e5 prefixes, word segmentation for the BKAI PhoBERT bi-encoder).
- `vi_rag_agent.fusion`: reciprocal rank fusion with deterministic tie-breaking.
- `metrics.paired_difference`: paired bootstrap comparison of two systems on the same queries.
- Release workflow refuses a version that is not greater than the latest tag.
- `scripts/run_dense.py` (Kaggle job `m3_dense`): three pre-registered encoders and RRF hybrids; results in `results/m3_dense.json`, report in `docs/reports/v0.3.0.md`.

## [0.2.1] - 2026-11-18

### Added
- Release automation: merging a PR titled `chore(release): vX.Y.Z` creates the annotated tag and the GitHub Release from this changelog (`.github/workflows/release.yml`, `scripts/release_notes.py`, tested).
- Milestone reports in `docs/reports/` (M1, M2) with a template and release procedure.

## [0.2.0] - 2026-11-18

### Added
- `vi_rag_agent.metrics`: recall@k, precision@k, hit@k, MRR@k, nDCG@k (graded) and `evaluate()` over a run, with hand-computed tests.
- `metrics.bootstrap_ci`: percentile bootstrap confidence interval over per-query values.
- `vi_rag_agent.text`: NFC normalisation and syllable tokenisation for Vietnamese.
- `vi_rag_agent.bm25`: vectorised Okapi BM25 (Lucene idf, deterministic tie-breaking), tested against a loop implementation of the formula.
- `vi_rag_agent.data`: UIT-ViQuAD 2.0 to passage-retrieval benchmark (dedup, stable IDs, answerable/unanswerable subsets).
- `scripts/run_bm25.py` and the `eval` workflow: run the M2 baseline on GitHub Actions and commit `results/m2_bm25.json`.
- M2 baseline results (BM25 on UIT-ViQuAD 2.0) in the README, with bootstrap confidence intervals and documented data caveats.

## [0.1.0] - 2026-11-18

### Added
- Project scaffold: `pyproject.toml`, ruff, pytest, GitHub Actions CI, PR and issue templates.
- `vi_rag_agent.chunking`: sentence-aware overlapping character chunker with unit tests.
