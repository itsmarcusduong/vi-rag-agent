"""Numbers for the results dashboard, read from ``results/*.json`` at run time.

Every row names the results file and the key path it came from, so the dashboard shows no
number that cannot be traced to a committed run. ``tests/test_demo.py`` checks each path
against the real files.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Spec:
    system: str
    file: str
    path: tuple[str, ...]  # path to a dict holding the value (and possibly its CI)
    value_key: str
    ci_path: tuple[str, ...] | None = None  # path to a [low, high] list, if any
    note: str = ""


# Validation MRR@10 on 2,653 answerable questions (M2-M4).
RETRIEVAL = [
    Spec(
        "BM25",
        "m3_dense.json",
        ("validation", "bm25", "metrics"),
        "mrr@10",
        ("validation", "bm25", "ci95_bootstrap", "mrr@10"),
    ),
    Spec(
        "vietnamese-sbert (dense)",
        "m3_dense.json",
        ("validation", "dense:vietnamese-sbert", "metrics"),
        "mrr@10",
        ("validation", "dense:vietnamese-sbert", "ci95_bootstrap", "mrr@10"),
    ),
    Spec(
        "BKAI bi-encoder (dense)",
        "m3_dense.json",
        ("validation", "dense:bkai-bi-encoder", "metrics"),
        "mrr@10",
        ("validation", "dense:bkai-bi-encoder", "ci95_bootstrap", "mrr@10"),
    ),
    Spec(
        "multilingual-e5-base (dense)",
        "m3_dense.json",
        ("validation", "dense:multilingual-e5-base", "metrics"),
        "mrr@10",
        ("validation", "dense:multilingual-e5-base", "ci95_bootstrap", "mrr@10"),
    ),
    Spec(
        "Hybrid BM25 + e5, RRF k=10 (used)",
        "m4_rerank.json",
        ("validation", "R0", "metrics"),
        "mrr@10",
        ("validation", "R0", "ci95_bootstrap", "mrr@10"),
        "ADR-0003",
    ),
    Spec(
        "+ MiniLM reranker (English)",
        "m4_rerank.json",
        ("validation", "R1", "metrics"),
        "mrr@10",
        ("validation", "R1", "ci95_bootstrap", "mrr@10"),
        "not used: hurts",
    ),
    Spec(
        "+ bge-reranker-v2-m3",
        "m4_rerank.json",
        ("validation", "R2", "metrics"),
        "mrr@10",
        ("validation", "R2", "ci95_bootstrap", "mrr@10"),
        "not used: p95 latency over 300 ms (ADR-0005)",
    ),
]

# Held-out answer F1 on answerable questions, Qwen3.5-9B 4-bit (M5).
ANSWERING = [
    Spec(
        "Closed book (no retrieval)",
        "m5_generation.json",
        ("heldout", "closed_book"),
        "f1",
        ("heldout", "closed_book", "f1_ci95"),
    ),
    Spec(
        "BM25 top-3",
        "m5_generation.json",
        ("heldout", "bm25_top3"),
        "f1",
        ("heldout", "bm25_top3", "f1_ci95"),
    ),
    Spec(
        "Hybrid top-3 (used)",
        "m5_generation.json",
        ("heldout", "hybrid_top3"),
        "f1",
        ("heldout", "hybrid_top3", "f1_ci95"),
        "ADR-0007",
    ),
]

# Held-out overall F1 including unanswerable questions (M5.1-M6).
SYSTEMS = [
    Spec(
        "P1 plain RAG + abstention (9B, reference)",
        "m51_agent.json",
        ("heldout", "P1"),
        "overall_f1",
        ("heldout", "P1", "overall_f1_ci95"),
        "ADR-0008",
    ),
    Spec(
        "A1 LangGraph search agent",
        "m51_agent.json",
        ("heldout", "A1"),
        "overall_f1",
        ("heldout", "A1", "overall_f1_ci95"),
        "not used: no gain (ADR-0008)",
    ),
    Spec(
        "A2 forced extra search",
        "m52_search.json",
        ("heldout", "A2"),
        "overall_f1",
        ("heldout", "A2", "overall_f1_ci95"),
        "not used: 3.2x latency (ADR-0009)",
    ),
    Spec(
        "S4 qwen3.5:4b via Ollama (served)",
        "m6_serving.json",
        ("heldout", "S4"),
        "overall_f1",
        ("heldout", "S4", "overall_f1_ci95"),
        "default in the service (ADR-0011)",
    ),
]

SERVED = ("O9", "S4", "S2", "Q4")


def _load(results_dir: Path, name: str, cache: dict) -> dict:
    if name not in cache:
        cache[name] = json.loads((results_dir / name).read_text(encoding="utf-8"))
    return cache[name]


def _get(d: dict, path: tuple[str, ...]):
    for key in path:
        d = d[key]
    return d


def rows(specs: list[Spec], results_dir: str | Path = "results") -> list[dict]:
    """One row per spec: system, value, ci_low, ci_high, note, source ("file: a.b.c")."""
    results_dir, cache, out = Path(results_dir), {}, []
    for s in specs:
        data = _load(results_dir, s.file, cache)
        value = float(_get(data, s.path)[s.value_key])
        low = high = None
        if s.ci_path:
            low, high = (float(x) for x in _get(data, s.ci_path))
        out.append(
            {
                "system": s.system,
                "value": value,
                "ci_low": low,
                "ci_high": high,
                "note": s.note,
                "source": f"{s.file}: {'.'.join(s.path + (s.value_key,))}",
            }
        )
    return out


def served_rows(results_dir: str | Path = "results") -> list[dict]:
    """M6 served models on validation: overall F1, GPU memory (T4) and latency p50 (T4)."""
    r = json.loads((Path(results_dir) / "m6_serving.json").read_text(encoding="utf-8"))
    selected = r["selection"]["selected"]
    out = []
    for s in SERVED:
        out.append(
            {
                "system": f"{s} {r['systems'][s]}",
                "overall_f1": float(r["validation"][s]["overall_f1"]),
                "gpu_gib": float(r["memory"][s]["size_vram_gib"]),
                "p50_s": float(r["latency"][s]["p50_s"]),
                "selected": s == selected,
                "source": "m6_serving.json: validation / memory / latency",
            }
        )
    p1 = r["latency"]["P1"]
    out.append(
        {
            "system": f"P1 {r['systems']['P1']} (HF, reference)",
            "overall_f1": float(r["validation"]["P1"]["overall_f1"]),
            "gpu_gib": None,
            "p50_s": float(p1["p50_s"]),
            "selected": False,
            "source": "m6_serving.json: validation / latency (memory not measured in M6)",
        }
    )
    return out


def headline(results_dir: str | Path = "results") -> dict:
    """The few numbers for the top of the dashboard."""
    retr = {x["system"]: x for x in rows(RETRIEVAL, results_dir)}
    ans = {x["system"]: x for x in rows(ANSWERING, results_dir)}
    sysr = {x["system"]: x for x in rows(SYSTEMS, results_dir)}
    return {
        "retrieval_mrr": retr["Hybrid BM25 + e5, RRF k=10 (used)"],
        "rag_f1": ans["Hybrid top-3 (used)"],
        "closed_book_f1": ans["Closed book (no retrieval)"],
        "served_overall_f1": sysr["S4 qwen3.5:4b via Ollama (served)"],
    }


def as_dicts(specs: list[Spec]) -> list[dict]:
    return [asdict(s) for s in specs]
