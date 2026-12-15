# ADR-0010: Serving with two generator backends (Ollama and HF)

Status: Accepted (2026-12-15) for the architecture. The default Ollama model is chosen by the M6 run
under [`docs/protocols/m6_serving.md`](../protocols/m6_serving.md) and recorded in a later ADR.

## Context
- P1 (ADR-0008) is Qwen3.5-9B in 4-bit NF4. It used 11-14.5 GB of GPU memory in M5-M5.2.
- The service must run with `docker compose up` from a clean clone on ordinary hardware, including the
  author's laptop (RTX 3050 Ti, 4 GB).
- No data, index or model weights may be committed (CLAUDE.md).

## Decision
- **One pipeline, pluggable generator.** Retrieval is ADR-0003 (hybrid top-3) and the prompt is P1's.
  The generator is an interface with three implementations:
  - `hf`: P1 itself (`transformers` + `bitsandbytes`), for a machine with a GPU of about 12 GB or more;
  - `ollama`: a small quantized model served by Ollama over HTTP, for small GPUs or the CPU;
  - `fake`: deterministic answers, for tests and CI only.
- **Docker.** The image contains the API and the retriever (CPU). `docker-compose.yml` adds an Ollama
  container. The `hf` backend runs from a Python environment with a GPU; no GPU image is provided.
- **Data at run time.** The container downloads the corpus from the Hugging Face mirror and builds the
  index on first start, cached in a volume. Nothing is baked into the image or the repository.
- **Measured, not assumed.** The README states the quality of the default Ollama model only from the M6
  run, next to P1's.

## Consequences
- The service a visitor can run is not P1; the README says so and gives the measured gap.
- First start takes minutes (download and embedding on the CPU); later starts use the cache.
- Two backends mean two code paths; the M6 parity gate checks that the HF path reproduces P1.

## Alternatives considered
- **HF only (P1):** exactly the measured system, but it does not run on the author's laptop or most
  visitors' machines.
- **Ollama only:** simplest, but P1 could no longer be served at all.
- **A hosted API (free tier):** not reproducible (model names and quotas change), and question text
  leaves the machine.
