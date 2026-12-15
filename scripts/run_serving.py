"""M6: served small model vs P1 (docs/protocols/m6_serving.md, issue #59).

Stages: load (the M5.1 samples) -> gate_retrieval (service retriever, MRR@10 = 0.8054) ->
gate_parity (P1 through the service pipeline, one request at a time, vs the stored M5.2 predictions)
-> ollama (install, start, pull) -> validation (O9, S4, S2, Q4: memory, 900 questions, latency) ->
selection -> determinism (50 questions) -> heldout (selected model, once, vs stored P1) -> examples.
Writes results/m6_serving.json (ids, predictions, scores; no dataset text); exit 1 if a stage fails.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_agent as ra  # noqa: E402
from run_dense import device, git_commit, gpu_name, score  # noqa: E402
from run_generation import contains_zero, library_versions, paired  # noqa: E402

from vi_rag_agent import __version__  # noqa: E402
from vi_rag_agent.progress import Progress, log  # noqa: E402
from vi_rag_agent.qa import grounded, overall_scores  # noqa: E402
from vi_rag_agent.service.generators import OllamaGenerator  # noqa: E402
from vi_rag_agent.service.pipeline import RAGPipeline  # noqa: E402
from vi_rag_agent.service.retriever import HybridRetriever  # noqa: E402

OUT = Path("results/m6_serving.json")
M52_REF = Path("results/m52_search.json")
HF_MODEL = "Qwen/Qwen3.5-9B"
OLLAMA_VERSION = "0.40.21"
OLLAMA_URL = "http://127.0.0.1:11434"
CONTROL = "O9"
SYSTEMS = {
    "O9": "qwen3.5:9b-q4_K_M",
    "S4": "qwen3.5:4b-q4_K_M",
    "S2": "qwen3.5:2b-q4_K_M",
    "Q4": "qwen3:4b-instruct-2507-q4_K_M",
}
CANDIDATES = ("S4", "S2", "Q4")
VRAM_LIMIT = 3.5 * 1024**3  # bytes
GATE_RETRIEVAL_TOL = 5e-5
PARITY_MIN_IDENTICAL, PARITY_F1_TOL = 0.95, 0.01
N_DETERMINISM, N_EXAMPLES, EXAMPLE_SEED, WARMUP = 50, 30, 6, 5


# ---------------- replaceable in tests ----------------
def make_hf_generator(model_name: str):  # pragma: no cover - needs a GPU
    from vi_rag_agent.generation import HFGenerator

    return HFGenerator(model_name, batch_size=1)


def make_query_encoder(spec):  # pragma: no cover - replaced in tests
    return ra.make_query_encoder(spec)


def make_ollama(model: str):
    return OllamaGenerator(model, OLLAMA_URL)


def sh(*args: str, check: bool = True) -> int:  # pragma: no cover - runs system commands
    log("+ " + " ".join(args))
    return subprocess.run(args, check=check).returncode


def install_ollama() -> None:  # pragma: no cover - Kaggle only
    """Install the pinned Ollama, start the server (one request at a time) and wait for it."""
    if shutil.which("zstd") is None:  # recent Ollama archives are .tar.zst
        # Kaggle images ship without apt package lists, so update first (run 49484438552 failed).
        sh("bash", "-c", "apt-get update -qq && apt-get install -y -qq zstd", check=False)
    if shutil.which("zstd") is None:
        raise RuntimeError("zstd is not available, so the Ollama archive cannot be extracted")
    sh(
        "bash",
        "-c",
        f"curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION={OLLAMA_VERSION} sh",
    )
    env = os.environ | {"OLLAMA_HOST": "127.0.0.1:11434", "OLLAMA_NUM_PARALLEL": "1"}
    log_file = open("/tmp/ollama.log", "w")  # noqa: SIM115 - lives for the whole run
    subprocess.Popen(["ollama", "serve"], env=env, stdout=log_file, stderr=subprocess.STDOUT)
    probe = make_ollama("none")
    for _ in range(60):
        try:
            log(f"Ollama {probe.version()} is up")
            return
        except Exception:
            time.sleep(2)
    raise RuntimeError("Ollama did not start; see /tmp/ollama.log")


def pull(model: str) -> None:  # pragma: no cover - Kaggle only
    sh("ollama", "pull", model)


def remove(model: str) -> None:  # pragma: no cover - Kaggle only
    sh("ollama", "rm", model, check=False)


def unload(gen) -> None:
    """Ask Ollama to drop the model from memory (keep_alive 0): the next one is measured alone."""
    try:
        gen._request("/api/generate", {"model": gen.model, "keep_alive": 0})
    except Exception as exc:  # pragma: no cover - best effort
        log(f"unload {gen.model} failed: {exc}")


def free_hf(gen) -> None:  # pragma: no cover - needs a GPU
    """Release P1 from the GPU and its weights from disk (room for the Ollama models)."""
    gen.close()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    shutil.rmtree(hub / ("models--" + HF_MODEL.replace("/", "--")), ignore_errors=True)


# ---------------- pure helpers (tested) ----------------
def select(val_summary: dict, vram: dict, val: dict, groups: dict) -> dict:
    """Protocol selection: eligible candidates by overall F1; a tie goes to the smaller model."""
    eligible = [c for c in CANDIDATES if vram.get(c) is not None and vram[c] <= VRAM_LIMIT]
    if not eligible:
        pool = [c for c in CANDIDATES if vram.get(c) is not None]
        chosen = min(pool, key=lambda c: vram[c])
        return {
            "selected": chosen,
            "eligible": [],
            "reason": "no candidate fits 3.5 GiB: smallest measured size_vram",
            "fits_4gb": False,
            "best_minus_runner_up": None,
        }
    ranked = sorted(eligible, key=lambda c: (-val_summary[c]["overall_f1"], vram[c]))
    if len(ranked) == 1:
        return {
            "selected": ranked[0],
            "eligible": eligible,
            "reason": "only eligible candidate",
            "fits_4gb": True,
            "best_minus_runner_up": None,
        }
    best, nxt = ranked[0], ranked[1]
    d = paired(val[nxt], val[best], groups)["f1"]
    if contains_zero(d["ci95"]):
        chosen = min((best, nxt), key=lambda c: vram[c])
        reason = f"{best} and {nxt} tie on overall F1 (CI contains 0): smaller size_vram"
    else:
        chosen, reason = best, "highest overall F1 on validation (CI excludes 0)"
    return {
        "selected": chosen,
        "eligible": eligible,
        "ranked": ranked,
        "reason": reason,
        "fits_4gb": True,
        "best_minus_runner_up": {"best": best, "runner_up": nxt, "f1": d},
    }


def parity(served: dict, ref: dict) -> dict:
    ids = sorted(served)
    identical = float(np.mean([served[q]["pred"] == ref[q]["pred"] for q in ids]))
    f1_served = float(np.mean([served[q]["f1"] for q in ids]))
    f1_ref = float(np.mean([ref[q]["f1"] for q in ids]))
    ok = identical >= PARITY_MIN_IDENTICAL and abs(f1_served - f1_ref) <= PARITY_F1_TOL
    return {
        "n": len(ids),
        "identical_rate": round(identical, 4),
        "overall_f1_served": round(f1_served, 4),
        "overall_f1_reference": round(f1_ref, 4),
        "min_identical": PARITY_MIN_IDENTICAL,
        "f1_tolerance": PARITY_F1_TOL,
        "passed": bool(ok),
    }


def latency_summary(seconds: dict) -> dict:
    values = list(seconds.values())
    return {
        "p50_s": ra.percentile(values, 50),
        "p95_s": ra.percentile(values, 95),
        "mean_s": round(float(np.mean(values)), 3),
        "per_question_s": seconds,
    }


def main() -> int:
    started = datetime.now(timezone.utc)
    status: dict[str, str] = {}
    payload: dict = {
        "experiment": "m6_serving",
        "issue": 59,
        "protocol": "docs/protocols/m6_serving.md",
        "created_utc": started.isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "package_version": __version__,
        "systems": {"P1": HF_MODEL, **SYSTEMS},
        "stage_status": status,
        "per_question": {},
        "latency": {},
        "memory": {},
    }

    def finish(code: int) -> int:
        payload["environment"] = {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "device": device(),
            "gpu": gpu_name(),
            "libraries": library_versions(),
            "runner": os.environ.get("RUNNER_NAME") or os.environ.get("VI_RAG_RUNNER", "local"),
        }
        payload["wall_time_s"] = round((datetime.now(timezone.utc) - started).total_seconds(), 1)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({"stage_status": status}, indent=2), flush=True)
        log(f"finished with exit code {code}, results in {OUT}")
        return code

    def fail(stage: str, exc: Exception) -> int:
        status[stage] = f"FAILED: {type(exc).__name__}: {exc}"
        traceback.print_exc()
        return finish(1)

    # ---------------- load ----------------
    log("stage: load (the M5.1 samples, same draws)")
    try:
        ctx = ra.load_context(payload)
        ref = json.loads(M52_REF.read_text(encoding="utf-8"))
        ref_val = ref["per_question"]["validation"]["P1"]
        ref_held = ref["per_question"]["heldout"]["P1"]
        missing = [q for q in ctx.val_set if q not in ref_val] + [
            q for q in ctx.held_set if q not in ref_held
        ]
        if missing:
            raise ValueError(f"{len(missing)} sampled questions have no stored P1 prediction")
        bench, golds, groups, questions = ctx.bench, ctx.golds, ctx.groups, ctx.questions
        doc_ids = ctx.dense.doc_ids
        retriever = HybridRetriever(
            doc_ids,
            [bench.corpus[d] for d in doc_ids],
            ctx.dense.embeddings,
            make_query_encoder(ctx.e5),
        )
        status["load"] = "OK"
        log("stage load: OK")
    except Exception as exc:
        return fail("load", exc)

    # ---------------- gate 1: retrieval through the service retriever ----------------
    log("stage: gate 1: retrieval through the service retriever (one query at a time)")
    try:
        ref_mrr, _ = ra.references()
        progress, runs = Progress(len(ctx.val_ans_q), "service retrieval"), {}
        for q in ctx.val_ans_q:
            runs[q] = retriever.search(questions[q], k=10)
            progress.update()
        gate, _ = score(runs, ctx.val_rel)
        mrr = gate["metrics"]["mrr@10"]
        same_top3 = float(np.mean([runs[q][:3] == ctx.hybrid_runs[q][:3] for q in runs]))
        payload["gates"] = {
            "retrieval": {
                "target": ref_mrr,
                "reproduced": mrr,
                "same_top3_as_batched_rate": round(same_top3, 4),
            }
        }
        log(f"gate retrieval: MRR@10 {mrr} (target {ref_mrr}); same top-3 {same_top3:.4f}")
        if abs(mrr - ref_mrr) > GATE_RETRIEVAL_TOL:
            status["gate_retrieval"] = f"FAILED: {mrr} != {ref_mrr}"
            return finish(1)
        status["gate_retrieval"] = "OK"
        log("stage gate_retrieval: OK")
    except Exception as exc:
        return fail("gate_retrieval", exc)

    def record(q: str, a) -> dict:
        s = overall_scores(a.answer, golds.get(q, []))
        return {
            "pred": a.answer,
            "abstained": s["abstained"],
            "em": s["em"],
            "f1": s["f1"],
            "grounded": grounded(a.answer, a.passages),
            "shown": a.passage_ids,
            "tokens": a.tokens,
            "calls": 1,
            "searches": 0,
            "seconds": a.timings["total_s"],
        }

    def run(pipe: RAGPipeline, qids: list[str], label: str) -> dict:
        progress, pq = Progress(len(qids), label), {}
        for q in qids:
            pq[q] = record(q, pipe.answer(questions[q]))
            progress.update()
        return pq

    def timed(pipe: RAGPipeline, label: str) -> dict:
        for q in ctx.lat_set[:WARMUP]:
            pipe.answer(questions[q])
        progress, seconds = Progress(len(ctx.lat_set), label), {}
        for q in ctx.lat_set:
            t0 = time.perf_counter()
            pipe.answer(questions[q])
            seconds[q] = round(time.perf_counter() - t0, 4)
            progress.update()
        return latency_summary(seconds)

    # ---------------- gate 2: serving parity with P1 ----------------
    log("stage: gate 2: P1 through the service pipeline vs stored M5.2 predictions")
    try:
        hf = make_hf_generator(HF_MODEL)
        payload["model_revision"] = getattr(hf, "revision", None)
        pipe = RAGPipeline(retriever, bench.corpus, hf, backend="hf", model=HF_MODEL)
        for q in ctx.lat_set[:WARMUP]:
            pipe.answer(questions[q])
        served = run(pipe, ctx.lat_set, "P1 served (parity)")
        result = parity(served, ref_val)
        payload["gates"]["parity"] = result
        payload["per_question"]["parity_P1"] = served
        payload["latency"]["P1"] = latency_summary({q: r["seconds"] for q, r in served.items()})
        log(f"gate parity: {result}")
        if not result["passed"]:
            status["gate_parity"] = (
                f"FAILED: identical {result['identical_rate']}, F1 "
                f"{result['overall_f1_served']} vs {result['overall_f1_reference']}"
            )
            return finish(1)
        free_hf(hf)
        status["gate_parity"] = "OK"
        log("stage gate_parity: OK")
    except Exception as exc:
        return fail("gate_parity", exc)

    # ---------------- Ollama ----------------
    log(f"stage: ollama (install {OLLAMA_VERSION}, start, pull)")
    try:
        install_ollama()
        probe = make_ollama("none")
        payload["ollama"] = {"version": probe.version(), "settings": probe.chat_payload([], 48)}
        payload["ollama"]["settings"].pop("messages")
        payload["ollama"]["settings"].pop("model")
        status["ollama"] = "OK"
        log("stage ollama: OK")
    except Exception as exc:
        return fail("ollama", exc)

    # ---------------- validation: every Ollama system ----------------
    log("stage: validation (O9, S4, S2, Q4)")
    val, digests, leaks, vram = {}, {}, {}, {}
    try:
        for name, tag in SYSTEMS.items():
            log(f"system {name}: {tag}")
            pull(tag)
            gen = make_ollama(tag)
            digests[name] = gen.digest()
            pipe = RAGPipeline(retriever, bench.corpus, gen, backend="ollama", model=tag)
            pipe.answer(questions[ctx.val_set[0]])  # warm-up: load the model
            vram[name] = gen.size_vram()
            log(f"{name} size_vram {vram[name]} bytes")
            val[name] = run(pipe, ctx.val_set, f"{name} validation")
            payload["latency"][name] = timed(pipe, f"{name} latency")
            leaks[name] = gen.think_leaks
            unload(gen)
            if name == CONTROL:
                remove(tag)
        payload["memory"] = {
            n: {"size_vram_bytes": v, "size_vram_gib": round(v / 1024**3, 3) if v else None}
            for n, v in vram.items()
        }
        payload["memory"]["limit_bytes"] = int(VRAM_LIMIT)
        payload["ollama"]["digests"] = digests
        payload["ollama"]["think_leaks"] = leaks
        ref_p1 = {q: ref_val[q] for q in ctx.val_set}
        systems = {"P1": ref_p1, **val}
        payload["validation"] = {n: ra.summarise(pq, golds, groups) for n, pq in systems.items()}
        payload["validation"]["paired"] = {
            f"{n}_minus_P1": paired(ref_p1, val[n], groups) for n in SYSTEMS
        } | {f"{n}_minus_{CONTROL}": paired(val[CONTROL], val[n], groups) for n in CANDIDATES}
        payload["per_question"]["validation"] = val
        status["validation"] = "OK"
        log("stage validation: OK")
    except Exception as exc:
        payload["per_question"]["validation"] = val
        return fail("validation", exc)

    # ---------------- selection ----------------
    log("stage: selection")
    sel = select(payload["validation"], vram, val, groups)
    payload["selection"] = sel
    chosen, tag = sel["selected"], SYSTEMS[sel["selected"]]
    log(f"selected {chosen} ({tag}): {sel['reason']}")

    # ---------------- determinism and held-out (selected model) ----------------
    log("stage: determinism and held-out (selected model, once)")
    try:
        gen = make_ollama(tag)
        pipe = RAGPipeline(retriever, bench.corpus, gen, backend="ollama", model=tag)
        sub = ctx.val_set[:N_DETERMINISM]
        again = run(pipe, sub, f"{chosen} determinism re-run")
        payload["determinism"] = {
            "n": len(sub),
            "identical_rate": round(
                float(np.mean([again[q]["pred"] == val[chosen][q]["pred"] for q in sub])), 4
            ),
        }
        held = run(pipe, ctx.held_set, f"{chosen} held-out")
        ref_p1_held = {q: ref_held[q] for q in ctx.held_set}
        payload["heldout"] = {
            "P1": ra.summarise(ref_p1_held, golds, groups),
            chosen: ra.summarise(held, golds, groups),
            "selected_minus_P1": paired(ref_p1_held, held, groups),
        }
        payload["per_question"]["heldout"] = {chosen: held}
        status["heldout"] = "OK"
        log("stage heldout: OK")
    except Exception as exc:
        return fail("heldout", exc)

    payload["decision"] = {
        "default_ollama_model": tag,
        "system": chosen,
        "fits_4gb": sel["fits_4gb"],
        "selected_minus_P1_overall_f1": payload["heldout"]["selected_minus_P1"]["f1"],
        "p1_stays_reference": True,
        "evaluated_on": "held-out train articles (ADR-0006), not the test split",
    }
    rng = np.random.default_rng(EXAMPLE_SEED)
    payload["examples"] = {
        f"validation/{n}": [
            {"qid": q, "pred": pq[q]["pred"]} for q in ra.sample_ids(sorted(pq), N_EXAMPLES, rng)
        ]
        for n, pq in val.items()
    } | {
        f"heldout/{chosen}": [
            {"qid": q, "pred": held[q]["pred"]}
            for q in ra.sample_ids(sorted(held), N_EXAMPLES, rng)
        ]
    }
    return finish(0)


if __name__ == "__main__":
    sys.exit(main())
