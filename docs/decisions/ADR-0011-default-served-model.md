# ADR-0011: Default served model is qwen3.5:4b-q4_K_M (Ollama)

Status: Accepted (2026-12-15), from the M6 run under
[`docs/protocols/m6_serving.md`](../protocols/m6_serving.md).

## Context
ADR-0010 left the default Ollama model to the M6 run. Results:
[`results/m6_serving.json`](../../results/m6_serving.json), report
[`docs/reports/v1.0.0.md`](../reports/v1.0.0.md).

## Decision
- **Default:** `qwen3.5:4b-q4_K_M` (S4) in `docker-compose.yml` and in `service/build.py`. Selected by
  the protocol rule: S4, Q4 and S2 fit 3.5 GiB; S4 and Q4 tie on validation overall F1, and S4 is the
  smaller (2.92 vs 2.96 GiB).
- **Measured gap to P1:** held-out overall F1 S4 - P1 = +0.011 [-0.006, +0.029], a tie.
- **P1 stays the reference configuration** (ADR-0008) and remains available through the `hf` backend.

## Consequences
- The service runs on a 4 GB GPU, with quality comparable to P1 on held-out overall F1.
- S4 abstains more and is less often grounded (automatic check 88.8% vs 97.8% on validation); the README
  says so.
- Memory and latency were measured on a T4. On the author's 4 GB laptop the model fits only partly on the
  GPU (15 of 33 layers, one manual observation; see the v1.0.0 report), so answers take seconds there.

## Alternatives considered
- **Q4 (`qwen3:4b-instruct-2507`):** tied on overall F1, but abstains on 13.8% of answerable questions and
  is grounded 72.5% of the time.
- **S2 (`qwen3.5:2b`), the provisional default:** much worse (-0.103 vs P1).
