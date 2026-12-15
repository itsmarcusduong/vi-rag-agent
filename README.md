# vi-rag-agent

Vietnamese retrieval-augmented generation (RAG) and agentic question answering, built so that every
claim comes with a measurement.

> **Status: v1.1.0 released (M7, Streamlit demo); all planned milestones done.**
> BM25, dense (FAISS) and hybrid (RRF) retrieval, a reranking study, end-to-end answer generation, an
> agent-vs-plain-RAG study, an extra-retrieval study and the served small model are measured, and the
> system runs as a FastAPI service in Docker with a Streamlit demo and results dashboard. Numbers below are filled in only
> from real runs committed under `results/` (see [docs/EVALUATION.md](docs/EVALUATION.md)).

## Goals

- Measure retrieval honestly: recall@k, MRR and nDCG@k on a held-out Vietnamese question set.
- Compare BM25, dense (multilingual and Vietnamese encoders + FAISS), hybrid (reciprocal rank fusion) and cross-encoder reranking.
- Measure answers end to end (EM/F1 with confidence intervals), not only retrieval.
- Add a tool-using agent (LangGraph) and evaluate whether it beats plain RAG, including latency and cost.
- Ship it: FastAPI service, Docker image, CI, reproducible configs.

## Architecture

Current system (measured, v1.0.0):

```text
question ──► BM25 ─┐
                   ├─ RRF (k = 10) ──► top-3 passages ──► Qwen3.5-9B, 4-bit (local, transformers) ──► answer
question ──► e5 ───┘   ADR-0003                     ADR-0007, prompt with abstention (ADR-0008)
```

Served (M6, [ADR-0010](docs/decisions/ADR-0010-serving-backends.md), [ADR-0011](docs/decisions/ADR-0011-default-served-model.md)): a FastAPI service in Docker with two generator backends. By default the same pipeline answers with `qwen3.5:4b-q4_K_M` through Ollama (2.9 GiB of GPU memory), which ties the configuration above on held-out; the HF backend serves the configuration above on a GPU of about 12 GB. Measured and not adopted: a cross-encoder reranker
(ADR-0005), a LangGraph search agent (ADR-0008) and a forced extra-retrieval step (ADR-0009).

## Results

Passage retrieval on UIT-ViQuAD 2.0: 5,317 unique passages from 184 Wikipedia
articles; the gold document is the passage each question was written on. Numbers are copied from
[`results/m3_dense.json`](results/m3_dense.json) (Kaggle T4 GPU via the GitHub Actions bridge, commit
`ef08c5b`) and [`results/m2_bm25.json`](results/m2_bm25.json). Brackets: 95% bootstrap CI;
ΔMRR is the paired difference against BM25 on the same questions.

**Validation (answerable, 2,653 questions): all candidates.** The best dense and
hybrid systems were selected here, by MRR@10, before looking at test.

| System | recall@1 | recall@5 | recall@10 | recall@100 | MRR@10 [95% CI] | ΔMRR vs BM25 [95% CI] |
|---|---|---|---|---|---|---|
| Hybrid RRF: BM25 + e5-base | 0.712 | 0.908 | 0.947 | 0.994 | 0.798 [0.785-0.811] | +0.054 [+0.044, +0.064] |
| Dense: multilingual-e5-base | 0.656 | 0.876 | 0.920 | 0.988 | 0.749 [0.735-0.763] | +0.005 [-0.009, +0.020] |
| BM25 (k1=1.5, b=0.75) | 0.663 | 0.856 | 0.900 | 0.974 | 0.744 [0.729-0.759] | reference |
| Hybrid RRF: BM25 + BKAI | 0.637 | 0.847 | 0.904 | 0.989 | 0.729 [0.714-0.744] | -0.015 [-0.029, -0.002] |
| Hybrid RRF: BM25 + vietnamese-sbert | 0.520 | 0.762 | 0.844 | 0.979 | 0.623 [0.606-0.639] | -0.121 [-0.136, -0.106] |
| Dense: BKAI vietnamese-bi-encoder | 0.522 | 0.737 | 0.791 | 0.929 | 0.611 [0.595-0.628] | -0.133 [-0.150, -0.115] |
| Dense: keepitreal/vietnamese-sbert | 0.320 | 0.555 | 0.641 | 0.862 | 0.420 [0.404-0.437] | -0.324 [-0.343, -0.306] |

**Test: only BM25 and the selected systems.**

| Questions (n) | System | recall@1 | recall@5 | recall@10 | MRR@10 [95% CI] | ΔMRR vs BM25 [95% CI] |
|---|---|---|---|---|---|---|
| test, all (7,301) | BM25 (k1=1.5, b=0.75) | 0.629 | 0.835 | 0.883 | 0.717 [0.707-0.725] | reference |
| test, all (7,301) | Dense: multilingual-e5-base | 0.637 | 0.853 | 0.906 | 0.730 [0.721-0.738] | +0.013 [+0.005, +0.023] |
| test, all (7,301) | Hybrid RRF: BM25 + e5-base | 0.688 | 0.890 | 0.934 | 0.776 [0.768-0.783] | +0.059 [+0.053, +0.065] |
| test, passage unseen in train (5,181) | BM25 (k1=1.5, b=0.75) | 0.609 | 0.822 | 0.873 | 0.699 [0.688-0.710] | reference |
| test, passage unseen in train (5,181) | Dense: multilingual-e5-base | 0.626 | 0.854 | 0.905 | 0.723 [0.712-0.733] | +0.024 [+0.013, +0.035] |
| test, passage unseen in train (5,181) | Hybrid RRF: BM25 + e5-base | 0.675 | 0.884 | 0.930 | 0.766 [0.756-0.775] | +0.067 [+0.060, +0.074] |

Findings: hybrid BM25 + multilingual-e5-base beats BM25 on validation and on both test sets, with
paired intervals that exclude zero. e5 alone ties BM25 on validation MRR (slightly ahead on recall@10) and is slightly
ahead on test. The two
Vietnamese PhoBERT-based encoders are below BM25 here; see [the M3 report](docs/reports/v0.3.0.md) for why
that comparison may be unfair to them (confirmed in [M3.1](docs/reports/v0.3.1.md): word segmentation lifts vietnamese-sbert
from 0.420 to 0.510 MRR@10, still below BM25; tuning RRF to k = 10 adds +0.006 MRR on test). Caveats: small corpus, one gold passage per question (recall is a
lower bound), and the test split marks every question as answerable.

**Reranking (M4, [report](docs/reports/v0.4.0.md)).** On validation, the English `ms-marco-MiniLM-L6-v2` reranker
lowers MRR@10 by 0.249; the multilingual `bge-reranker-v2-m3` raises it by 0.110 (to 0.915) but takes
1031 ms (p95) per question on a T4, above the pre-registered 300 ms limit, so no reranker is used for now.

**Answer generation (M5, [report](docs/reports/v0.5.0.md), [ADR-0007](docs/decisions/ADR-0007-m5-answering-configuration.md)).**
Three free open LLMs in 4-bit on a Kaggle T4, scored with SQuAD-style EM/F1 on Vietnamese syllables;
95% CIs from a paired bootstrap over passages. The model and the number of passages were chosen on 1,000
validation questions. The decision was checked once on 2,000 held-out train questions, because the public
test split has no gold answers ([ADR-0006](docs/decisions/ADR-0006-m5-heldout-from-train.md)). Numbers
are copied from [`results/m5_generation.json`](results/m5_generation.json).

| Validation (1,000), hybrid top-3 | EM | F1 [95% CI] | closed-book F1 |
|---|---|---|---|
| Qwen3.5-9B (selected) | 0.533 | 0.762 [0.740, 0.786] | 0.210 |
| Qwen3.5-4B | 0.484 | 0.742 [0.720, 0.766] | 0.152 |
| Gemma 4 E4B-it | 0.413 | 0.680 [0.654, 0.706] | 0.128 |

| Held-out (2,000), Qwen3.5-9B | EM | F1 [95% CI] | ΔF1 vs hybrid top-3 [95% CI] |
|---|---|---|---|
| hybrid top-3 (selected) | 0.436 | 0.705 [0.689, 0.720] | reference |
| BM25 top-3 | 0.391 | 0.647 [0.629, 0.664] | -0.058 [-0.071, -0.045] |
| closed-book | 0.054 | 0.225 [0.212, 0.238] | -0.480 [-0.498, -0.461] |

Findings: retrieval is what makes the answers work (+0.48 F1 over answering from memory). The hybrid
retriever's M3 advantage holds once answers are scored. Three passages tie five and beat one. With the
gold passage alone (validation), F1 reaches 0.865, which bounds what better retrieval could add. Cost:
about 1.5 s per question and 11.2 GB of GPU memory on a T4, too large for a 4 GB local GPU (see M6 below
for the served model).

**Agent vs plain RAG (M5.1, [report](docs/reports/v0.6.0.md), [ADR-0008](docs/decisions/ADR-0008-m51-plain-rag-with-abstention.md)).**
Same reader and retriever; the question set now includes unanswerable questions, scored SQuAD 2.0 style
(credit for abstaining only when there is no answer). The agent (LangGraph, up to 2 extra searches) was
compared with plain RAG that may abstain. Numbers come from
[`results/m51_agent.json`](results/m51_agent.json) and the blind human check
[`results/m51_faithfulness.json`](results/m51_faithfulness.json).

| Held-out (1,500, incl. unanswerable) | overall F1 [95% CI] | answerable F1 | abstains on unanswerable | searches / q | p50 s | human: supported |
|---|---|---|---|---|---|---|
| P1 + abstention (selected) | 0.560 [0.537, 0.584] | 0.688 | 30.4% | 0.00 | 1.83 | 100.0% |
| A1 agent (LangGraph) | 0.546 [0.524, 0.570] | 0.617 | 40.4% | 0.00 | 2.44 | 98.0% |

Findings: allowing abstention helps (+0.087 overall F1 over the M5 prompt on validation), but the system
catches only about 30% of unanswerable questions. The agent was **not adopted**: it ties plain RAG
(-0.014 [-0.030, +0.003]) and, with three passages already in its prompt, it **never chose to search**
in 2,400 questions, so the value of extra retrieval is still untested. Answers are grounded: 99 of 100
human-checked answers are supported by the passages shown.

**Does extra retrieval help? (M5.2, [report](docs/reports/v0.7.0.md), [ADR-0009](docs/decisions/ADR-0009-m52-no-extra-retrieval.md)).**
Same questions as M5.1. Three variants were compared against P1:
- a forced search with a model-written query (A2);
- the agent started from one passage (A3);
- a control reading the top-6 (C6).

Numbers come from [`results/m52_search.json`](results/m52_search.json).

| Validation (900, incl. unanswerable) | overall F1 [95% CI] | gold passage shown | questions with a search | p50 s |
|---|---|---|---|---|
| P1 plain RAG + abstention (top-3) | 0.597 [0.568, 0.628] | 86.9% | 0.0% | 2.13 |
| C6 plain RAG, top-6 (control) | 0.609 [0.580, 0.639] | 92.1% | 0.0% | not measured |
| A2 forced model-written search | 0.594 [0.565, 0.624] | 89.8% | 100.0% | 6.79 |
| A3 agent from top-1 | 0.560 [0.531, 0.590] | 69.9% | 0.0% | 1.92 |

Findings: forcing a search shows the gold passage more often (86.9% -> 89.8%) but does not improve the
answers. On held-out, A2 vs P1 is +0.002 [-0.012, +0.015], at 3.2x the latency. Simply reading more
passages (C6) does at least as well with no extra call. Even with one passage, the agent never chose to
search. P1 is kept.

**Served small model vs P1 (M6, [report](docs/reports/v1.0.0.md), [ADR-0011](docs/decisions/ADR-0011-default-served-model.md)).**
Four models served through Ollama (q4_K_M) were measured on the same questions as P1, through the service
code; both reproduction gates passed (retrieval MRR@10 0.8054; P1 through the service 99.5% identical on 200
questions). Selected on validation among models that fit 3.5 GiB, then compared once on held-out. Numbers
come from [`results/m6_serving.json`](results/m6_serving.json); memory and latency are T4 measurements.

| Held-out (1,500, incl. unanswerable) | overall F1 [95% CI] | GPU memory GiB | p50 s (T4) |
|---|---|---|---|
| P1 Qwen/Qwen3.5-9B (HF, NF4) | 0.560 [0.537, 0.584] | not measured | 1.80 |
| S4 qwen3.5:4b-q4_K_M (Ollama) | 0.572 [0.548, 0.594] | 2.92 | 0.79 |

S4 - P1 on held-out: +0.011 [-0.006, +0.029] (a tie: the 95% CI contains 0).

Findings: the 4B model ties P1 at 2.9 GiB of GPU memory (P1 peaked at 11-14.5 GB in M5-M5.2) and less
than half its latency, so it is the service default. It abstains more on questions without an answer and is less often grounded by the
automatic check (88.8% vs 97.8% on validation). The same 9B model scored higher through Ollama than
through transformers (+0.027 on validation), mostly by abstaining more; the cause (quantization, chat
template or runtime) was not isolated. The 2B model is clearly worse (-0.103).

## Run the service and the demo (Docker)

```powershell
docker compose up --build
# demo (Streamlit): http://localhost:8501   ·   API docs: http://localhost:8000/docs
# wait for "Application startup complete" before asking; or call the API (PowerShell):
Invoke-RestMethod http://localhost:8000/ask -Method Post -ContentType "application/json; charset=utf-8" -Body '{"question": "Sông Hồng chảy qua những tỉnh nào?"}'
```

`/ask` returns the answer, whether the system abstained, the three passages it read and the timings.
The demo ([ADR-0012](docs/decisions/ADR-0012-streamlit-demo.md)) has two pages: **Ask** shows the answer,
the passages with the answer highlighted and the timings; **Results** is a dashboard of the measured
results, read at run time from `results/*.json` (each chart names its source file).
The first start downloads the corpus, the e5 encoder and the Ollama model into Docker volumes (several
GB, a few minutes); later starts reuse them. Add `-f docker-compose.gpu.yml` to run Ollama on an NVIDIA
GPU. The default Ollama model is `qwen3.5:4b-q4_K_M`, selected and measured in M6 (see Results); set
`OLLAMA_MODEL` to use another. To serve Qwen3.5-9B (4-bit, about 12 GB of GPU memory) instead, install
`.[api,dense,data,retrieval,generation]` and run `uvicorn vi_rag_agent.service.api:app` with
`VRA_GENERATOR=hf` ([ADR-0010](docs/decisions/ADR-0010-serving-backends.md)).

Verified: CI builds the image from a clean checkout and serves `/ask` in smoke mode (tiny built-in
corpus, fake generator). The author ran the full `docker compose` quick start, with and without the GPU
override, on a Windows laptop with Docker Desktop and an RTX 3050 Ti (4 GB). There the default model fits
only partly on the GPU (Windows keeps part of the memory and Ollama also reserves room for the model's
unused vision encoder), so part of it runs on the CPU: the first question waits for the model to load and
later ones take seconds rather than the T4's sub-second p50. Timings from that machine are one manual
observation, recorded in the [v1.0.0 report](docs/reports/v1.0.0.md), not a benchmark.

**Limits.** Answers come only from the UIT-ViQuAD 2.0 passages (Vietnamese Wikipedia, about 2018), so
questions about the present ("who is the current ...") get answers that were true in that text, not today.
The system answers or abstains from three retrieved passages; it does not browse the web.

## Quick start (development)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest
```

Optional extras: `.[retrieval]` (BM25, FAISS), `.[data]` (UIT-ViQuAD download), `.[dense]`
(sentence-transformers encoders), `.[generation]` (4-bit LLM answering, GPU), `.[agent]` (LangGraph search agent), `.[api]`
(FastAPI service), `.[demo]` (Streamlit demo: `streamlit run app/streamlit_app.py`).
GPU experiments run on Kaggle from GitHub Actions; see [docs/KAGGLE.md](docs/KAGGLE.md).

## Project layout

```text
src/vi_rag_agent/   library: data, BM25, dense retrieval, RRF fusion, metrics, QA scoring, generation, agent
  service/          serving: hybrid retriever, generator backends (Ollama, HF, fake), pipeline, FastAPI app
  demo/             demo helpers: API client, answer highlighting, results extraction for the dashboard
app/                Streamlit demo (ask page, results dashboard)
scripts/            one script per experiment (run_*.py), report tables, Kaggle job tools, release notes
results/            JSON results of real runs (the only source of reported numbers)
tests/              pytest suite (metrics checked against hand-computed values)
docs/               evaluation protocol, experiment protocols, ADRs, milestone reports
Dockerfile          API + retriever image (CPU); docker-compose.yml adds Ollama (.gpu.yml for NVIDIA)
Dockerfile.demo     Streamlit demo image (port 8501)
.github/            CI, eval, Kaggle and release workflows; PR and issue templates
```

## Roadmap and reports

See [PLAN.md](PLAN.md) (milestones and done criteria), [docs/decisions/](docs/decisions/) (ADRs) and
[docs/protocols/](docs/protocols/) (experiment protocols, merged before each run). Each finished milestone has a report in
[docs/reports/](docs/reports/) (data, method, results with confidence intervals, threats to validity). Work is tracked as GitHub milestones, issues and pull requests;
releases are tagged with semantic versions (`v0.N.0` per milestone, `v1.0.0` when complete).

## Data and licenses

Only public datasets and models are used. Their licenses, as found on the source pages, are recorded
in [docs/EVALUATION.md](docs/EVALUATION.md); UIT-ViQuAD 2.0 is treated as non-commercial (not fully
verified) and is downloaded at run time, never committed. Code in this repository is MIT licensed.
Parts of the design come from the author's own university coursework (Information Retrieval); nothing
is copied from third-party repositories.
