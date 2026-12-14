"""M5.1: agent vs plain RAG (docs/protocols/m51_agent.md, issue #44).

Stages: load -> gate_retrieval -> gate_generation -> validation (P0, P1, A1) -> latency -> heldout
(selected plain system vs A1, run once) -> decision. Writes results/m51_agent.json with stage_status
and per-question predictions (ids only, no dataset text); exits 1 if a stage fails.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_dense import device, encode_all, git_commit, gpu_name, score  # noqa: E402
from run_generation import (  # noqa: E402
    contains_zero,
    heldout_pool,
    library_versions,
    paired,
    peak_memory_gb,
    reset_peak_memory,
    sample_ids,
)

from vi_rag_agent import __version__  # noqa: E402
from vi_rag_agent.agent import build_agent, run_agent  # noqa: E402
from vi_rag_agent.bm25 import BM25Params, BM25Retriever  # noqa: E402
from vi_rag_agent.data import HF_DATASET, load_viquad  # noqa: E402
from vi_rag_agent.dense import ENCODERS, DenseRetriever  # noqa: E402
from vi_rag_agent.fusion import reciprocal_rank_fusion  # noqa: E402
from vi_rag_agent.generation import (  # noqa: E402
    SYSTEM_RAG,
    SYSTEM_RAG_ABSTAIN,
    build_messages,
    clean_answer,
)
from vi_rag_agent.metrics import paired_cluster_difference  # noqa: E402
from vi_rag_agent.progress import Progress, log  # noqa: E402
from vi_rag_agent.qa import grounded, overall_scores  # noqa: E402

OUT = Path("results/m51_agent.json")
M3_REF = Path("results/m3_ablation.json")
M5_REF = Path("results/m5_generation.json")
MODEL = "Qwen/Qwen3.5-9B"
DEPTH, RRF_K, TOP_K = 100, 10, 3
M5_VAL_N, M5_HELD_N = 1000, 2000
N_VAL_ANS, N_VAL_UN, N_HELD_ANS, N_HELD_UN, N_LATENCY = 600, 300, 1000, 500, 200
N_FAITH, N_EXAMPLES, WARMUP = 50, 30, 5
SEED, FAITH_SEED, EXAMPLE_SEED = 51, 52, 53
GATE_RETRIEVAL_TOL, GATE_GENERATION_TOL, LATENCY_RATIO = 5e-5, 0.003, 2.0
PLAIN = {"P0": SYSTEM_RAG, "P1": SYSTEM_RAG_ABSTAIN}


def make_generator(model_name: str):  # pragma: no cover - replaced in tests
    from vi_rag_agent.generation import HFGenerator

    return HFGenerator(model_name)


def make_query_encoder(spec):  # pragma: no cover - replaced in tests
    """Encoder for queries written at run time (agent searches, latency timing)."""
    from sentence_transformers import SentenceTransformer

    from vi_rag_agent.dense import prepare

    model = SentenceTransformer(spec.model_name, device=device())
    model.max_seq_length = spec.max_seq_length

    def encode(texts: list[str]) -> np.ndarray:
        return model.encode(
            prepare(texts, spec, "query", None), convert_to_numpy=True, normalize_embeddings=True
        )

    return encode


class HybridSearch:
    """ADR-0003 hybrid retrieval for one query at a time, skipping passages already shown."""

    def __init__(self, bm25, dense, encode):
        self.bm25, self.dense, self.encode = bm25, dense, encode

    def search(self, query: str, k: int = TOP_K, exclude=()) -> list[str]:
        lexical = [d for d, _ in self.bm25.search(query, k=DEPTH)]
        semantic = [d for d, _ in self.dense.search_embeddings(self.encode([query]), k=DEPTH)[0]]
        fused = reciprocal_rank_fusion([lexical, semantic], k=RRF_K, top_n=DEPTH)
        return [d for d, _ in fused if d not in exclude][:k]


def references() -> tuple[float, float]:
    m3 = json.loads(M3_REF.read_text(encoding="utf-8"))
    m5 = json.loads(M5_REF.read_text(encoding="utf-8"))
    return (
        m3["a2_held_out"]["validation/answerable"]["selected"]["metrics"]["mrr@10"],
        m5["stage_b"]["B0_hybrid_top3"]["f1"],
    )


def plain_record(pred: str, golds: list[str], shown: list[str], texts: list[str], n: int) -> dict:
    s = overall_scores(pred, golds)
    return {
        "pred": pred,
        "abstained": s["abstained"],
        "em": s["em"],
        "f1": s["f1"],
        "grounded": grounded(pred, texts),
        "tokens": n,
        "calls": 1,
        "searches": 0,
        "shown": shown,
    }


def percentile(values: list[float], q: float) -> float | None:
    return round(float(np.percentile(values, q)), 3) if values else None


def summarise(pq: dict, golds: dict, groups: dict, seconds: float | None = None) -> dict:
    """Overall (SQuAD 2.0 style) and component metrics for one system on one question set."""
    zero = {q: {"em": 0.0, "f1": 0.0} for q in pq}
    out: dict = {"n": len(pq)}
    for m in ("em", "f1"):
        d = paired_cluster_difference(zero, pq, m, groups)
        out[f"overall_{m}"] = round(d["mean_diff"], 4)
        out[f"overall_{m}_ci95"] = [round(x, 4) for x in d["ci95"]]
    ans = [q for q in pq if golds.get(q)]
    una = [q for q in pq if not golds.get(q)]
    out["n_answerable"], out["n_unanswerable"] = len(ans), len(una)
    if ans:
        sub = {q: pq[q] for q in ans}
        zero_a = {q: {"f1": 0.0} for q in ans}
        d = paired_cluster_difference(zero_a, sub, "f1", groups)
        out["answerable_f1"] = round(d["mean_diff"], 4)
        out["answerable_f1_ci95"] = [round(x, 4) for x in d["ci95"]]
        out["answerable_em"] = round(float(np.mean([pq[q]["em"] for q in ans])), 4)
        out["false_abstention_rate"] = round(float(np.mean([pq[q]["abstained"] for q in ans])), 4)
    if una:
        out["abstention_rate_unanswerable"] = round(
            float(np.mean([pq[q]["abstained"] for q in una])), 4
        )
    answered = [pq[q]["grounded"] for q in pq if pq[q]["grounded"] is not None]
    out["n_answered"] = len(answered)
    out["grounded_rate"] = round(float(np.mean(answered)), 4) if answered else None
    for key in ("tokens", "calls", "searches"):
        out[f"mean_{key}"] = round(float(np.mean([pq[q][key] for q in pq])), 3)
    formats = [pq[q]["valid_format"] for q in pq if "valid_format" in pq[q]]
    if formats:
        out["valid_format_rate"] = round(float(np.mean(formats)), 4)
    if seconds:
        out["questions_per_second"] = round(len(pq) / seconds, 3)
    return out


def decide(diff: dict, p50_agent: float | None, p50_plain: float | None) -> dict:
    """Protocol decision: adopt the agent only if its overall F1 gain has a CI above 0 and its
    p50 latency is at most LATENCY_RATIO times the plain system's."""
    ratio = round(p50_agent / p50_plain, 3) if p50_agent is not None and p50_plain else None
    better = diff["ci95"][0] > 0
    fast_enough = ratio is not None and ratio <= LATENCY_RATIO
    return {
        "a1_minus_plain_overall_f1": diff,
        "latency_ratio_p50": ratio,
        "latency_limit": LATENCY_RATIO,
        "a1_better": better,
        "a1_within_latency_limit": fast_enough,
        "agent_adopted": better and fast_enough,
    }


def load_context(payload: dict) -> SimpleNamespace:
    """Load ViQuAD, draw the M5.1 samples and build hybrid runs (shared by M5.1 and M5.2).

    Adds samples/dataset/first_stage to ``payload``. Raises on any problem; the caller records the
    load stage as FAILED.
    """
    log("loading UIT-ViQuAD 2.0")
    bench = load_viquad()
    log(f"loaded {len(bench.corpus)} passages")
    doc_ids = list(bench.corpus)
    texts = [bench.corpus[d] for d in doc_ids]
    golds = {**bench.answers["validation"], **bench.answers["train"]}
    groups = {q: next(iter(r)) for s in ("validation", "train") for q, r in bench.qrels[s].items()}
    questions = {**bench.queries["validation"], **bench.queries["train"]}
    val_ans_q, val_rel = bench.subset("validation", True)
    val_un_q, _ = bench.subset("validation", False)

    # M5 samples, drawn exactly as in scripts/run_generation.py (validation first, seed 0).
    rng0 = np.random.default_rng(0)
    m5_val = sample_ids([q for q in val_ans_q if golds.get(q)], M5_VAL_N, rng0)
    pool_ans, excluded = heldout_pool(bench, golds)
    m5_held = sample_ids(pool_ans, M5_HELD_N, rng0)
    pool_un, _ = heldout_pool(bench, golds, answerable=False)

    rng = np.random.default_rng(SEED)
    val_ans = sample_ids(m5_val, N_VAL_ANS, rng)
    val_un = sample_ids(list(val_un_q), N_VAL_UN, rng)
    held_ans = sample_ids(m5_held, N_HELD_ANS, rng)
    held_un = sample_ids(pool_un, N_HELD_UN, rng)
    val_set = sorted(val_ans + val_un)
    held_set = sorted(held_ans + held_un)
    lat_set = sample_ids(val_set, N_LATENCY, rng)
    for name, ids in (("validation", val_set), ("heldout", held_set), ("m5_val", m5_val)):
        if not ids:
            raise ValueError(f"empty sample: {name}")
    payload["samples"] = {
        "seed": SEED,
        "validation_answerable": len(val_ans),
        "validation_unanswerable": len(val_un),
        "heldout_answerable": len(held_ans),
        "heldout_unanswerable": len(held_un),
        "latency_subset": len(lat_set),
        "pools": {
            "validation_unanswerable": len(val_un_q),
            "heldout_answerable": len(pool_ans),
            "heldout_unanswerable": len(pool_un),
            "train_articles_excluded": excluded,
        },
    }
    payload["dataset"] = {"hf_id": HF_DATASET, **bench.stats()}

    bm25 = BM25Retriever(doc_ids, texts, BM25Params(1.5, 0.75))
    need = sorted(set(val_ans_q) | set(m5_val) | set(val_set) | set(held_set))
    e5 = ENCODERS["multilingual-e5-base"]
    log(f"encoding {len(texts)} passages and {len(need)} questions with e5")
    p_emb, q_emb, e5_stats = encode_all(e5, texts, {"q": [questions[q] for q in need]})
    dense = DenseRetriever(doc_ids, p_emb, backend="faiss")
    hybrid_runs = {}
    for q, h in zip(need, dense.search_embeddings(q_emb["q"], k=DEPTH), strict=True):
        lexical = [d for d, _ in bm25.search(questions[q], k=DEPTH)]
        fused = reciprocal_rank_fusion([lexical, [d for d, _ in h]], k=RRF_K, top_n=DEPTH)
        hybrid_runs[q] = [d for d, _ in fused]
    payload["first_stage"] = {"e5": e5_stats, "rrf_k": RRF_K, "top_k": TOP_K}
    log(f"samples: validation {len(val_set)}, held-out {len(held_set)}, latency {len(lat_set)}")
    return SimpleNamespace(
        bench=bench,
        golds=golds,
        groups=groups,
        questions=questions,
        val_ans_q=val_ans_q,
        val_rel=val_rel,
        m5_val=m5_val,
        val_ans=val_ans,
        val_un=val_un,
        val_set=val_set,
        held_set=held_set,
        lat_set=lat_set,
        bm25=bm25,
        dense=dense,
        e5=e5,
        hybrid_runs=hybrid_runs,
    )


def main() -> int:
    started = datetime.now(timezone.utc)
    status: dict[str, str] = {}
    payload: dict = {
        "experiment": "m51_agent",
        "issue": 44,
        "protocol": "docs/protocols/m51_agent.md",
        "created_utc": started.isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "package_version": __version__,
        "model": MODEL,
        "stage_status": status,
        "per_question": {},
        "latency": {},
    }

    def finish(code: int) -> int:
        payload["environment"] = {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "device": device(),
            "gpu": gpu_name(),
            "libraries": library_versions() | {"langgraph": _version("langgraph")},
            "runner": os.environ.get("RUNNER_NAME") or os.environ.get("VI_RAG_RUNNER", "local"),
        }
        payload["wall_time_s"] = round((datetime.now(timezone.utc) - started).total_seconds(), 1)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({"stage_status": status}, indent=2), flush=True)
        log(f"finished with exit code {code}, results in {OUT}")
        return code

    # ---------------- load ----------------
    log("stage: load")
    try:
        ctx = load_context(payload)
        bench, golds, groups, questions = ctx.bench, ctx.golds, ctx.groups, ctx.questions
        val_ans_q, val_rel, m5_val = ctx.val_ans_q, ctx.val_rel, ctx.m5_val
        val_ans, val_un, val_set, held_set = ctx.val_ans, ctx.val_un, ctx.val_set, ctx.held_set
        lat_set, bm25, dense, e5 = ctx.lat_set, ctx.bm25, ctx.dense, ctx.e5
        hybrid_runs = ctx.hybrid_runs
        status["load"] = "OK"
        log("stage load: OK")
    except Exception as exc:
        status["load"] = f"FAILED: {type(exc).__name__}: {exc}"
        traceback.print_exc()
        return finish(1)

    # ---------------- gate 1: retrieval ----------------
    log("stage: gate 1: retrieval")
    ref_mrr, ref_f1 = references()
    gate, _ = score({q: hybrid_runs[q] for q in val_ans_q}, val_rel)
    payload["gates"] = {"retrieval": {"target": ref_mrr, "reproduced": gate["metrics"]["mrr@10"]}}
    log(f"gate retrieval: MRR@10 {gate['metrics']['mrr@10']} (target {ref_mrr})")
    if abs(gate["metrics"]["mrr@10"] - ref_mrr) > GATE_RETRIEVAL_TOL:
        status["gate_retrieval"] = f"FAILED: {gate['metrics']['mrr@10']} != {ref_mrr}"
        return finish(1)
    status["gate_retrieval"] = "OK"
    log("stage gate_retrieval: OK")

    def top(q: str) -> list[str]:
        return hybrid_runs[q][:TOP_K]

    def run_plain(gen, system: str, qids: list[str]) -> tuple[dict, float]:
        msgs = [
            build_messages(questions[q], [bench.corpus[d] for d in top(q)], system) for q in qids
        ]
        t0 = time.perf_counter()
        raw, n_tokens = gen.generate(msgs)
        elapsed = time.perf_counter() - t0
        pq = {}
        for q, r, n in zip(qids, raw, n_tokens, strict=True):
            shown = top(q)
            pq[q] = plain_record(clean_answer(r), golds.get(q, []), shown, _texts(shown), n)
        return pq, elapsed

    def _texts(ids: list[str]) -> list[str]:
        return [bench.corpus[d] for d in ids]

    # ---------------- gate 2: generation ----------------
    log("stage: gate 2: generation")
    try:
        gen = make_generator(MODEL)
        payload["model_revision"] = getattr(gen, "revision", None)
        payload["model_load_s"] = round(getattr(gen, "load_s", 0.0), 1)
        reset_peak_memory()
        gate_pq, gate_s = run_plain(gen, SYSTEM_RAG, m5_val)
        reproduced = round(float(np.mean([gate_pq[q]["f1"] for q in m5_val])), 4)
        log(f"gate generation: P0 F1 {reproduced} (target {ref_f1})")
        payload["gates"]["generation"] = {
            "target_f1": ref_f1,
            "reproduced_f1": reproduced,
            "tolerance": GATE_GENERATION_TOL,
        }
        if abs(reproduced - ref_f1) > GATE_GENERATION_TOL:
            status["gate_generation"] = f"FAILED: P0 F1 {reproduced} != M5 {ref_f1}"
            return finish(1)
        status["gate_generation"] = "OK"
        log("stage gate_generation: OK")
    except Exception as exc:
        status["gate_generation"] = f"FAILED: {type(exc).__name__}: {exc}"
        traceback.print_exc()
        return finish(1)

    hybrid = HybridSearch(bm25, dense, make_query_encoder(e5))

    def generate_one(messages: list[dict], max_new_tokens: int) -> tuple[str, int]:
        out, n = gen.generate([messages], max_new_tokens=max_new_tokens)
        return out[0], n[0]

    def search_fn(query: str, exclude: set[str]) -> list[tuple[str, str]]:
        return [(d, bench.corpus[d]) for d in hybrid.search(query, TOP_K, exclude)]

    graph = build_agent(generate_one, search_fn)

    def agent_record(q: str, initial: list[str]) -> dict:
        res = run_agent(graph, questions[q], [(d, bench.corpus[d]) for d in initial])
        s = overall_scores(res.answer, golds.get(q, []))
        return {
            "pred": res.answer,
            "abstained": s["abstained"],
            "em": s["em"],
            "f1": s["f1"],
            "grounded": grounded(res.answer, res.texts),
            "tokens": res.tokens,
            "calls": res.calls,
            "searches": res.searches,
            "shown": res.shown,
            "valid_format": res.valid_format,
        }

    def run_a1(qids: list[str]) -> tuple[dict, float]:
        t0 = time.perf_counter()
        progress, pq = Progress(len(qids), f"A1 agent x{len(qids)}"), {}
        for q in qids:
            pq[q] = agent_record(q, top(q))
            progress.update()
        return pq, time.perf_counter() - t0

    # ---------------- validation ----------------
    log("stage: validation")
    val, val_s = {}, {}
    try:
        p0_un, s_un = run_plain(gen, SYSTEM_RAG, val_un)
        val["P0"] = {**{q: gate_pq[q] for q in val_ans}, **p0_un}
        val["P1"], val_s["P1"] = run_plain(gen, SYSTEM_RAG_ABSTAIN, val_set)
        val["A1"], val_s["A1"] = run_a1(val_set)
        payload["validation"] = {
            name: summarise(pq, golds, groups, val_s.get(name)) for name, pq in val.items()
        }
        d = paired(val["P0"], val["P1"], groups)["f1"]
        if contains_zero(d["ci95"]):
            selected, reason = "P0", "P1 - P0 overall F1 CI contains 0: P0 kept"
        elif d["mean_diff"] > 0:
            selected, reason = "P1", "P1 better than P0 on overall F1 (CI above 0)"
        else:
            selected, reason = "P0", "P0 better than P1 on overall F1 (CI below 0)"
        payload["selection"] = {"selected_plain": selected, "reason": reason, "p1_minus_p0": d}
        payload["validation"]["a1_vs_selected"] = paired(val[selected], val["A1"], groups)
        payload["per_question"]["validation"] = val
        payload["peak_gpu_gb"] = peak_memory_gb()
        status["validation"] = "OK"
        log("stage validation: OK")
    except Exception as exc:
        status["validation"] = f"FAILED: {type(exc).__name__}: {exc}"
        traceback.print_exc()
        payload["per_question"]["validation"] = val
        return finish(1)

    # ---------------- latency (batch size 1, live retrieval) ----------------
    log("stage: latency (batch size 1, live retrieval)")
    try:
        for name in ("P0", "P1", "A1"):

            def one(q: str, name: str = name) -> None:
                initial = hybrid.search(questions[q], TOP_K)
                if name == "A1":
                    agent_record(q, initial)
                else:
                    msgs = [build_messages(questions[q], _texts(initial), PLAIN[name])]
                    gen.generate(msgs)

            for q in lat_set[:WARMUP]:
                one(q)
            seconds, progress = {}, Progress(len(lat_set), f"latency {name} (batch 1)")
            for q in lat_set:
                t0 = time.perf_counter()
                one(q)
                seconds[q] = round(time.perf_counter() - t0, 4)
                progress.update()
            values = list(seconds.values())
            payload["latency"][name] = {
                "p50_s": percentile(values, 50),
                "p95_s": percentile(values, 95),
                "mean_s": round(float(np.mean(values)), 3),
                "per_question_s": seconds,
            }
        status["latency"] = "OK"
        log("stage latency: OK")
    except Exception as exc:
        status["latency"] = f"FAILED: {type(exc).__name__}: {exc}"
        traceback.print_exc()
        return finish(1)

    # ---------------- held-out (once): selected plain system vs A1 ----------------
    log("stage: held-out (once): selected plain system vs A1")
    held, held_s = {}, {}
    try:
        held[selected], held_s[selected] = run_plain(gen, PLAIN[selected], held_set)
        held["A1"], held_s["A1"] = run_a1(held_set)
        gen.close()
        payload["heldout"] = {
            name: summarise(pq, golds, groups, held_s[name]) for name, pq in held.items()
        }
        payload["heldout"]["a1_vs_selected"] = paired(held[selected], held["A1"], groups)
        payload["per_question"]["heldout"] = held
        status["heldout"] = "OK"
        log("stage heldout: OK")
    except Exception as exc:
        status["heldout"] = f"FAILED: {type(exc).__name__}: {exc}"
        traceback.print_exc()
        payload["per_question"]["heldout"] = held
        return finish(1)

    # ---------------- decision, samples for the human check and the report ----------------
    log("stage: decision, samples for the human check and the report")
    payload["decision"] = {
        "selected_plain": selected,
        **decide(
            payload["heldout"]["a1_vs_selected"]["f1"],
            payload["latency"]["A1"]["p50_s"],
            payload["latency"][selected]["p50_s"],
        ),
        "evaluated_on": "held-out train articles (ADR-0006), not the test split",
    }
    rng_f = np.random.default_rng(FAITH_SEED)
    payload["faithfulness_sample"] = {
        name: sample_ids([q for q in held_set if not held[name][q]["abstained"]], N_FAITH, rng_f)
        for name in (selected, "A1")
    }
    rng_e = np.random.default_rng(EXAMPLE_SEED)
    payload["examples"] = {
        f"{split}/{name}": [
            {"qid": q, "pred": pq[q]["pred"]} for q in sample_ids(sorted(pq), N_EXAMPLES, rng_e)
        ]
        for split, systems in (("validation", val), ("heldout", held))
        for name, pq in systems.items()
    }
    return finish(0)


def _version(name: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return None


if __name__ == "__main__":
    sys.exit(main())
