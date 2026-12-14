"""M5.2: does extra retrieval help? (docs/protocols/m52_search.md, issue #50).

Stages: load (the M5.1 samples) -> gate_retrieval -> gate_generation (P1 on validation = M5.1) ->
validation (C6, A2, A3) -> latency (P1, A2, A3) -> selection (A2 vs A3) -> heldout (P1 vs the
selected variant, once) -> decision. Writes results/m52_search.json with per-question records
(ids, predictions, queries; no dataset text); exits 1 if a stage fails.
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

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_agent as ra  # noqa: E402
from run_dense import device, git_commit, gpu_name, score  # noqa: E402
from run_generation import contains_zero, library_versions, paired, peak_memory_gb  # noqa: E402

from vi_rag_agent import __version__  # noqa: E402
from vi_rag_agent.agent import build_agent, parse_query, run_agent  # noqa: E402
from vi_rag_agent.generation import (  # noqa: E402
    QUERY_MAX_NEW_TOKENS,
    SYSTEM_RAG_ABSTAIN,
    build_messages,
    build_query_messages,
    clean_answer,
)
from vi_rag_agent.progress import Progress, log  # noqa: E402
from vi_rag_agent.qa import grounded, overall_scores  # noqa: E402

OUT = Path("results/m52_search.json")
M51_REF = Path("results/m51_agent.json")
MODEL = ra.MODEL
TOP_K, C6_K, A3_START = 3, 6, 1
GATE_RETRIEVAL_TOL, GATE_GENERATION_TOL = 5e-5, 0.003
N_EXAMPLES, EXAMPLE_SEED, WARMUP = 30, 53, 5


def make_generator(model_name: str):  # pragma: no cover - replaced in tests
    return ra.make_generator(model_name)


def make_query_encoder(spec):  # pragma: no cover - replaced in tests
    return ra.make_query_encoder(spec)


def references() -> tuple[float, float]:
    m3 = json.loads(ra.M3_REF.read_text(encoding="utf-8"))
    m51 = json.loads(M51_REF.read_text(encoding="utf-8"))
    return (
        m3["a2_held_out"]["validation/answerable"]["selected"]["metrics"]["mrr@10"],
        m51["validation"]["P1"]["overall_f1"],
    )


def diagnostics(pq: dict, golds: dict) -> dict:
    """Gold-passage-shown before/after the search, search rate and query format validity."""
    out = {}
    for key in ("gold_before", "gold_after"):
        out[f"{key}_rate"] = round(float(np.mean([r[key] for r in pq.values()])), 4)
    ans = [q for q in pq if golds.get(q)]
    if ans:
        out["answerable_gold_after_rate"] = round(
            float(np.mean([pq[q]["gold_after"] for q in ans])), 4
        )
    out["searched_rate"] = round(float(np.mean([r["searches"] > 0 for r in pq.values()])), 4)
    valid = [r["query_valid"] for r in pq.values() if "query_valid" in r]
    if valid:
        out["query_valid_rate"] = round(float(np.mean(valid)), 4)
    return out


def main() -> int:
    started = datetime.now(timezone.utc)
    status: dict[str, str] = {}
    payload: dict = {
        "experiment": "m52_search",
        "issue": 50,
        "protocol": "docs/protocols/m52_search.md",
        "created_utc": started.isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "package_version": __version__,
        "model": MODEL,
        "stage_status": status,
        "per_question": {},
        "latency": {},
    }

    holder: dict = {}

    def finish(code: int) -> int:
        payload["oom_splits"] = getattr(holder.get("gen"), "oom_splits", None)
        payload["environment"] = {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "device": device(),
            "gpu": gpu_name(),
            "libraries": library_versions() | {"langgraph": ra._version("langgraph")},
            "runner": os.environ.get("RUNNER_NAME") or os.environ.get("VI_RAG_RUNNER", "local"),
        }
        payload["wall_time_s"] = round((datetime.now(timezone.utc) - started).total_seconds(), 1)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({"stage_status": status}, indent=2), flush=True)
        log(f"finished with exit code {code}, results in {OUT}")
        return code

    # ---------------- load (the M5.1 samples, same draws) ----------------
    log("stage: load (the M5.1 samples, same draws)")
    try:
        ctx = ra.load_context(payload)
        status["load"] = "OK"
        log("stage load: OK")
    except Exception as exc:
        status["load"] = f"FAILED: {type(exc).__name__}: {exc}"
        traceback.print_exc()
        return finish(1)
    bench, golds, groups, questions = ctx.bench, ctx.golds, ctx.groups, ctx.questions
    runs = ctx.hybrid_runs

    # ---------------- gate 1: retrieval ----------------
    log("stage: gate 1: retrieval")
    ref_mrr, ref_f1 = references()
    gate, _ = score({q: runs[q] for q in ctx.val_ans_q}, ctx.val_rel)
    payload["gates"] = {"retrieval": {"target": ref_mrr, "reproduced": gate["metrics"]["mrr@10"]}}
    log(f"gate retrieval: MRR@10 {gate['metrics']['mrr@10']} (target {ref_mrr})")
    if abs(gate["metrics"]["mrr@10"] - ref_mrr) > GATE_RETRIEVAL_TOL:
        status["gate_retrieval"] = f"FAILED: {gate['metrics']['mrr@10']} != {ref_mrr}"
        return finish(1)
    status["gate_retrieval"] = "OK"
    log("stage gate_retrieval: OK")

    def texts(ids: list[str]) -> list[str]:
        return [bench.corpus[d] for d in ids]

    def record(q: str, pred: str, shown: list[str], initial: list[str], **extra) -> dict:
        s = overall_scores(pred, golds.get(q, []))
        return {
            "pred": pred,
            "abstained": s["abstained"],
            "em": s["em"],
            "f1": s["f1"],
            "grounded": grounded(pred, texts(shown)),
            "shown": shown,
            "gold_before": groups[q] in initial,
            "gold_after": groups[q] in shown,
            **extra,
        }

    def run_plain(qids: list[str], k: int) -> tuple[dict, float]:
        msgs = [build_messages(questions[q], texts(runs[q][:k]), SYSTEM_RAG_ABSTAIN) for q in qids]
        t0 = time.perf_counter()
        raw, n = gen.generate(msgs)
        elapsed = time.perf_counter() - t0
        pq = {}
        for q, r, t in zip(qids, raw, n, strict=True):
            shown = runs[q][:k]
            pq[q] = record(q, clean_answer(r), shown, shown, tokens=t, calls=1, searches=0)
        return pq, elapsed

    # ---------------- gate 2: P1 on validation reproduces M5.1 ----------------
    log("stage: gate 2: P1 on validation reproduces M5.1")
    try:
        gen = make_generator(MODEL)
        holder["gen"] = gen
        payload["model_revision"] = getattr(gen, "revision", None)
        val, val_s = {}, {}
        val["P1"], val_s["P1"] = run_plain(ctx.val_set, TOP_K)
        reproduced = round(float(np.mean([r["f1"] for r in val["P1"].values()])), 4)
        log(f"gate generation: P1 overall F1 {reproduced} (target {ref_f1})")
        payload["gates"]["generation"] = {
            "target_overall_f1": ref_f1,
            "reproduced_overall_f1": reproduced,
            "tolerance": GATE_GENERATION_TOL,
        }
        if abs(reproduced - ref_f1) > GATE_GENERATION_TOL:
            status["gate_generation"] = f"FAILED: P1 {reproduced} != M5.1 {ref_f1}"
            return finish(1)
        status["gate_generation"] = "OK"
        log("stage gate_generation: OK")
    except Exception as exc:
        status["gate_generation"] = f"FAILED: {type(exc).__name__}: {exc}"
        traceback.print_exc()
        return finish(1)

    hybrid = ra.HybridSearch(ctx.bm25, ctx.dense, make_query_encoder(ctx.e5))

    def run_a2(qids: list[str]) -> tuple[dict, float]:
        """A2: query writing (batched), retrieval, then the P1 answer over 6 passages (batched)."""
        t0 = time.perf_counter()
        initial = {q: runs[q][:TOP_K] for q in qids}
        step1 = [build_query_messages(questions[q], texts(initial[q])) for q in qids]
        raw1, n1 = gen.generate(step1, max_new_tokens=QUERY_MAX_NEW_TOKENS)
        log("A2: retrieving with the model-written queries")
        queries, shown = {}, {}
        for q, r in zip(qids, raw1, strict=True):
            queries[q] = parse_query(r, questions[q])
            shown[q] = initial[q] + hybrid.search(queries[q][0], TOP_K, set(initial[q]))
        step2 = [build_messages(questions[q], texts(shown[q]), SYSTEM_RAG_ABSTAIN) for q in qids]
        raw2, n2 = gen.generate(step2)
        elapsed = time.perf_counter() - t0
        pq = {}
        for q, r, t1, t2 in zip(qids, raw2, n1, n2, strict=True):
            pq[q] = record(
                q,
                clean_answer(r),
                shown[q],
                initial[q],
                tokens=t1 + t2,
                calls=2,
                searches=1,
                query=queries[q][0],
                query_valid=queries[q][1],
            )
        return pq, elapsed

    def generate_one(messages: list[dict], max_new_tokens: int) -> tuple[str, int]:
        out, n = gen.generate([messages], max_new_tokens=max_new_tokens)
        return out[0], n[0]

    def search_fn(query: str, exclude: set[str]) -> list[tuple[str, str]]:
        return [(d, bench.corpus[d]) for d in hybrid.search(query, TOP_K, exclude)]

    graph = build_agent(generate_one, search_fn)

    def a3_record(q: str, initial: list[str]) -> dict:
        res = run_agent(graph, questions[q], [(d, bench.corpus[d]) for d in initial])
        return record(
            q,
            res.answer,
            res.shown,
            initial,
            tokens=res.tokens,
            calls=res.calls,
            searches=res.searches,
            valid_format=res.valid_format,
        )

    def run_a3(qids: list[str]) -> tuple[dict, float]:
        t0 = time.perf_counter()
        progress, pq = Progress(len(qids), f"A3 agent x{len(qids)}"), {}
        for q in qids:
            pq[q] = a3_record(q, runs[q][:A3_START])
            progress.update()
        return pq, time.perf_counter() - t0

    # ---------------- validation ----------------
    log("stage: validation")
    try:
        val["C6"], val_s["C6"] = run_plain(ctx.val_set, C6_K)
        val["A2"], val_s["A2"] = run_a2(ctx.val_set)
        val["A3"], val_s["A3"] = run_a3(ctx.val_set)
        payload["validation"] = {
            name: ra.summarise(pq, golds, groups, val_s.get(name)) | diagnostics(pq, golds)
            for name, pq in val.items()
        }
        payload["validation"]["paired_vs_P1"] = {
            name: paired(val["P1"], val[name], groups) for name in ("C6", "A2", "A3")
        }
        payload["validation"]["a2_minus_c6"] = paired(val["C6"], val["A2"], groups)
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
        for name in ("P1", "A2", "A3"):

            def one(q: str, name: str = name) -> None:
                initial = hybrid.search(questions[q], TOP_K)
                if name == "P1":
                    gen.generate([build_messages(questions[q], texts(initial), SYSTEM_RAG_ABSTAIN)])
                elif name == "A2":
                    raw, _ = gen.generate(
                        [build_query_messages(questions[q], texts(initial))],
                        max_new_tokens=QUERY_MAX_NEW_TOKENS,
                    )
                    query, _ = parse_query(raw[0], questions[q])
                    shown = initial + hybrid.search(query, TOP_K, set(initial))
                    gen.generate([build_messages(questions[q], texts(shown), SYSTEM_RAG_ABSTAIN)])
                else:
                    a3_record(q, initial[:A3_START])

            for q in ctx.lat_set[:WARMUP]:
                one(q)
            seconds, progress = {}, Progress(len(ctx.lat_set), f"latency {name} (batch 1)")
            for q in ctx.lat_set:
                t0 = time.perf_counter()
                one(q)
                seconds[q] = round(time.perf_counter() - t0, 4)
                progress.update()
            values = list(seconds.values())
            payload["latency"][name] = {
                "p50_s": ra.percentile(values, 50),
                "p95_s": ra.percentile(values, 95),
                "mean_s": round(float(np.mean(values)), 3),
                "per_question_s": seconds,
            }
        status["latency"] = "OK"
        log("stage latency: OK")
    except Exception as exc:
        status["latency"] = f"FAILED: {type(exc).__name__}: {exc}"
        traceback.print_exc()
        return finish(1)

    # ---------------- selection on validation: A2 vs A3 ----------------
    log("stage: selection on validation: A2 vs A3")
    selected, reason, d = select_variant(val, payload["latency"], groups)
    payload["selection"] = {"selected": selected, "reason": reason, "a3_minus_a2": d}

    # ---------------- held-out (once): P1 vs the selected variant ----------------
    log("stage: held-out (once): P1 vs the selected variant")
    held, held_s = {}, {}
    try:
        held["P1"], held_s["P1"] = run_plain(ctx.held_set, TOP_K)
        runner = run_a2 if selected == "A2" else run_a3
        held[selected], held_s[selected] = runner(ctx.held_set)
        gen.close()
        payload["heldout"] = {
            name: ra.summarise(pq, golds, groups, held_s[name]) | diagnostics(pq, golds)
            for name, pq in held.items()
        }
        payload["heldout"]["selected_vs_P1"] = paired(held["P1"], held[selected], groups)
        payload["per_question"]["heldout"] = held
        status["heldout"] = "OK"
        log("stage heldout: OK")
    except Exception as exc:
        status["heldout"] = f"FAILED: {type(exc).__name__}: {exc}"
        traceback.print_exc()
        payload["per_question"]["heldout"] = held
        return finish(1)

    # ---------------- decision and examples ----------------
    log("stage: decision and examples")
    rule = ra.decide(
        payload["heldout"]["selected_vs_P1"]["f1"],
        payload["latency"][selected]["p50_s"],
        payload["latency"]["P1"]["p50_s"],
    )
    payload["decision"] = {
        "selected": selected,
        "minus_p1_overall_f1": rule["a1_minus_plain_overall_f1"],
        "latency_ratio_p50": rule["latency_ratio_p50"],
        "latency_limit": rule["latency_limit"],
        "better_than_p1": rule["a1_better"],
        "within_latency_limit": rule["a1_within_latency_limit"],
        "replaces_p1": rule["agent_adopted"],
        "evaluated_on": "held-out train articles (ADR-0006), not the test split",
    }
    rng_e = np.random.default_rng(EXAMPLE_SEED)
    payload["examples"] = {
        f"{split}/{name}": [
            {
                "qid": q,
                "pred": pq[q]["pred"],
                **({"query": pq[q]["query"]} if "query" in pq[q] else {}),
            }
            for q in ra.sample_ids(sorted(pq), N_EXAMPLES, rng_e)
        ]
        for split, systems in (("validation", val), ("heldout", held))
        for name, pq in systems.items()
    }
    return finish(0)


def select_variant(val: dict, latency: dict, groups: dict) -> tuple[str, str, dict]:
    """Higher overall F1 wins; if the A3 - A2 CI contains 0, the lower p50 latency wins."""
    d = paired(val["A2"], val["A3"], groups)["f1"]
    if contains_zero(d["ci95"]):
        faster = min(("A2", "A3"), key=lambda n: latency[n]["p50_s"])
        return faster, "A2 and A3 tie on overall F1 (CI contains 0): lower p50 latency", d
    best = "A3" if d["mean_diff"] > 0 else "A2"
    return best, "higher overall F1 on validation (CI excludes 0)", d


if __name__ == "__main__":
    sys.exit(main())
