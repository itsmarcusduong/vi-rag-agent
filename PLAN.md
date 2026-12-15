# Plan

Milestones and done criteria, written before the work they describe (M4 onward) or recorded after the
fact (M1-M3.1, marked). Criteria are not changed after results are seen; a new criterion goes into a new
milestone. Status is updated only with a link to evidence.

| Milestone | Release | Done when | Status |
|---|---|---|---|
| M1 Scaffold | v0.1.0 | CI green on `main`; tested chunker | Done (recorded after the fact) - #1 |
| M2 Evaluation harness + BM25 | v0.2.0 | metrics tested against hand-computed values; BM25 numbers from a real run in `results/` | Done (recorded after the fact) - #4, #5, `results/m2_bm25.json` |
| M3 Dense + hybrid | v0.3.0 | pre-registered encoders compared on validation; selected systems run once on test incl. passage-unseen subset | Done (recorded after the fact) - #12, #16, `results/m3_dense.json` |
| M3.1 Ablations | v0.3.1 | segmentation and RRF questions answered under a pre-registered rule | Done (recorded after the fact) - #18, #19, `results/m3_ablation.json` |
| M4 Reranking | v0.4.0 | protocol `docs/protocols/m4_rerank.md` merged before the run; reproduction gate passes; all rerankers reported on validation; decision rule applied on test once; report `docs/reports/v0.4.0.md` | Done - #23, #27, `results/m4_rerank.json`, ADR-0005 (no reranker) |
| M4.1 Cheaper reranking (optional) | v0.4.1 | new protocol: bge-reranker-v2-m3 on the top 10 / 20 under the same 300 ms p95 limit | Planned |
| M5 Answer generation | v0.5.0 | protocol `docs/protocols/m5_generation.md` merged first; three open LLMs (4-bit, T4) compared on validation; context ablation; downstream check of ADR-0003; decision rule applied once on held-out train articles (ADR-0006, the test split has no answers); report | Done - #29, `results/m5_generation.json`, ADR-0006, ADR-0007 |
| M5.1 Agent | v0.6.0 | agent (tool use) vs plain RAG on the same questions, with cost and latency; faithfulness on a checked sample | Done - #44, `results/m51_agent.json`, human check `results/m51_faithfulness.json`, ADR-0008 (agent not adopted) |
| M5.2 Search | v0.7.0 | does extra retrieval help? forced model-written search (A2) and agent from top-1 (A3) vs plain RAG with abstention (P1) | Done - #50, `results/m52_search.json`, ADR-0009 (no extra retrieval; P1 kept) |
| M6 Serving + release | v1.0.0 | FastAPI service and Docker image run from a clean clone; README quick start verified; final report; quality of the served small model measured against P1 under `docs/protocols/m6_serving.md` (added before any M6 work) | Done - v1.0.0 (#59; ADR-0010, ADR-0011) |
| M7 Demo UI | v1.1.0 | Streamlit app with an ask page (through the API) and a results dashboard read from `results/*.json`; tested logic and AppTest; Docker image in compose; opened on the author's machine | Done - v1.1.0 (#66; ADR-0012) |

Out of scope unless requested: open-domain distractor corpus, encoder fine-tuning (would need a split
that excludes passages shared with test, see ADR-0001).
