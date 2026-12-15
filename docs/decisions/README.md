# Architecture and process decisions

One file per decision: `ADR-NNNN-<short-name>.md` with Status, Context, Decision, Consequences.
A new ADR supersedes an old one; old ADRs are never edited except to mark them superseded.
ADR-0001 to ADR-0003 were written on 2026-11-22 to record decisions already in force (retrospective).

| ADR | Title | Status |
|---|---|---|
| [0001](ADR-0001-data-and-splits.md) | Data, splits and use of the test set | Accepted (retrospective) |
| [0002](ADR-0002-kaggle-bridge.md) | GPU experiments on Kaggle from GitHub Actions | Accepted (retrospective) |
| [0003](ADR-0003-retriever.md) | Retriever: BM25 + multilingual-e5-base, RRF k = 10 | Accepted (retrospective) |
| [0004](ADR-0004-solo-workflow.md) | Solo-project workflow: protocols before runs, reproduction gate, conventions | Accepted |
| [0005](ADR-0005-no-reranker.md) | No reranker on top of the hybrid (M4) | Accepted |
| [0006](ADR-0006-m5-heldout-from-train.md) | M5 answers evaluated on held-out train articles (test split has no answers) | Accepted |
| [0007](ADR-0007-m5-answering-configuration.md) | Answer with Qwen3.5-9B (4-bit) over the hybrid top-3; RAG adopted | Accepted |
| [0008](ADR-0008-m51-plain-rag-with-abstention.md) | Plain RAG with abstention (P1); agent not adopted (it never searched) | Accepted |
| [0009](ADR-0009-m52-no-extra-retrieval.md) | No extra retrieval step (forced search ties P1 at 3.2x latency); keep P1 | Accepted |
| [0010](ADR-0010-serving-backends.md) | Serving with two generator backends (Ollama for small GPUs, HF for P1) | Accepted |
| [0011](ADR-0011-default-served-model.md) | Default served model: qwen3.5:4b-q4_K_M through Ollama (ties P1 on held-out) | Accepted |
| [0012](ADR-0012-streamlit-demo.md) | Streamlit demo (ask page + results dashboard) in its own container | Accepted |
