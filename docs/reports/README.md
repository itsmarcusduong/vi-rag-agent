# Milestone reports

One report per milestone, named after the release that closes it (`vX.Y.0.md`). A report is written
from the results files of that milestone; every number links back to a file under `results/`.
When a release PR is merged, the release workflow links the matching report from the GitHub Release.

| Milestone | Release | Report | Headline |
|---|---|---|---|
| M1 Scaffold | v0.1.0 | [v0.1.0.md](v0.1.0.md) | tooling, CI, tested chunker |
| M2 Evaluation harness and BM25 | v0.2.0 | [v0.2.0.md](v0.2.0.md) | BM25 on UIT-ViQuAD 2.0 validation: recall@5 0.856, MRR@10 0.744 |
| M3 Dense and hybrid retrieval | v0.3.0 | [v0.3.0.md](v0.3.0.md) | BM25 + e5-base RRF on test: MRR@10 0.776 (+0.059 [+0.053, +0.065] vs BM25) |
| M3.1 Ablations | v0.3.1 | [v0.3.1.md](v0.3.1.md) | segmentation lifts vietnamese-sbert MRR@10 0.420 -> 0.510; RRF k = 10 adds +0.006 MRR on test |
| M4 Reranking | v0.4.0 | [v0.4.0.md](v0.4.0.md) | English MS MARCO reranker hurts (ΔMRR -0.249); bge-reranker-v2-m3 +0.110 on validation but p95 1031 ms > 300 ms limit: not adopted |
| M5 Answer generation | v0.5.0 | [v0.5.0.md](v0.5.0.md) | Qwen3.5-9B (4-bit) on hybrid top-3: held-out F1 0.705; +0.480 vs closed-book, +0.058 vs BM25 top-3 |
| M5.1 Agent vs plain RAG | v0.6.0 | [v0.6.0.md](v0.6.0.md) | Agent not adopted: held-out overall F1 -0.014 [-0.030, +0.003] vs plain RAG with abstention; the agent never searched |
| M5.2 Search | v0.7.0 | [v0.7.0.md](v0.7.0.md) | Forced model-written search ties plain RAG (held-out +0.002 [-0.012, +0.015]) at 3.2x latency; the agent from top-1 never searched: P1 kept |
| M6 Serving | v1.0.0 | [v1.0.0.md](v1.0.0.md) | `qwen3.5:4b-q4_K_M` (Ollama, 2.92 GiB) ties P1 on held-out (+0.011 [-0.006, +0.029]); default served model |
| M7 Demo UI | v1.1.0 | [v1.1.0.md](v1.1.0.md) | Streamlit demo: ask page through the API and a results dashboard read from `results/*.json` (no new measurement) |

## Template

```markdown
# Milestone report: MN, <title>

| | |
|---|---|
| Release | vX.Y.0 |
| Pull requests | #.. |
| Results file | results/....json |
| Run | where, code commit, date |

## 1. Objective
## 2. Data (source, license, splits, leakage checks)
## 3. Method (fixed before running)
## 4. Results (copied from results files, with confidence intervals)
## 5. Error analysis
## 6. Threats to validity
## 7. Decisions and next steps
```

## Release procedure
1. Move the `Unreleased` CHANGELOG entries under `## [X.Y.Z] - YYYY-MM-DD`.
2. For a milestone release, add `docs/reports/vX.Y.0.md` and a row above.
3. Update the top-level `README.md`: the **Status** line names the new release (checked by
   `tests/test_readme.py`), and the Results section summarises the milestone with links to its
   results file and report.
4. Open a PR titled `chore(release): vX.Y.Z`; squash-merge it. The `release` workflow creates the
   annotated tag and the GitHub Release (pre-release while the version is 0.x).
