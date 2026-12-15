"""End-to-end test of scripts/run_serving.py (M6) on synthetic data: fake P1, fake Ollama server."""

import importlib.util
import io
import json
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("langgraph")

from test_run_agent import FakeGenerator, fake_bench, fake_encode_all, fake_query_encoder  # noqa: E402
from vi_rag_agent.generation import SYSTEM_RAG_ABSTAIN, build_messages, clean_answer  # noqa: E402
from vi_rag_agent.service.generators import OllamaGenerator  # noqa: E402

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location("run_serving", SCRIPTS / "run_serving.py")
rs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rs)
ra = rs.ra
GIB = 1024**3


class Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeOllamaServer:
    """Answers like P1 for 'good' models; 'bad' models always name the wrong dish."""

    def __init__(self, vram, bad=(), think=()):
        self.vram, self.bad, self.think = vram, set(bad), set(think)
        self.loaded = None
        self.chat_bodies = []

    def __call__(self, req, timeout):
        path = req.full_url.split("11434", 1)[1]
        body = json.loads(req.data) if req.data else None
        if path == "/api/version":
            out = {"version": "0.40.21"}
        elif path == "/api/tags":
            out = {"models": [{"name": t, "digest": f"d-{t}"} for t in rs.SYSTEMS.values()]}
        elif path == "/api/ps":
            out = {"models": [{"name": self.loaded, "size_vram": self.vram[self.loaded]}]}
        elif path == "/api/generate":
            self.loaded = None
            out = {}
        else:
            self.chat_bodies.append(body)
            self.loaded = body["model"]
            text = FakeGenerator().answer(body["messages"])
            if body["model"] in self.bad and "không có" not in text:
                text = "món999"
            if body["model"] in self.think:
                text = "<think>x</think>" + text
            out = {"message": {"content": text}, "eval_count": 2}
        return Resp(json.dumps(out).encode("utf-8"))


def reference(path):
    """Stored P1 predictions (as in results/m52_search.json) for the fake samples."""
    ctx = ra.load_context({})
    gen = FakeGenerator()
    pq = {}
    for q in ctx.val_set + ctx.held_set:
        shown = ctx.hybrid_runs[q][:3]
        texts = [ctx.bench.corpus[d] for d in shown]
        raw = gen.answer(build_messages(ctx.questions[q], texts, SYSTEM_RAG_ABSTAIN))
        pq[q] = ra.plain_record(clean_answer(raw), ctx.golds.get(q, []), shown, texts, 3)
    val = {q: pq[q] for q in ctx.val_set}
    held = {q: pq[q] for q in ctx.held_set}
    path.write_text(
        json.dumps({"per_question": {"validation": {"P1": val}, "heldout": {"P1": held}}}),
        encoding="utf-8",
    )
    return ctx


VRAM = {t: GIB for t in rs.SYSTEMS.values()} | {rs.SYSTEMS["O9"]: 7 * GIB}


@pytest.fixture
def run(tmp_path, monkeypatch):
    for mod in (ra, rs):
        monkeypatch.setattr(mod, "device", lambda: "cpu")
        monkeypatch.setattr(mod, "gpu_name", lambda: None)
        monkeypatch.setattr(mod, "git_commit", lambda: "test")
    monkeypatch.setattr(ra, "load_viquad", fake_bench)
    monkeypatch.setattr(ra, "encode_all", fake_encode_all)
    monkeypatch.setattr(rs, "make_query_encoder", fake_query_encoder)
    monkeypatch.setattr(rs, "make_hf_generator", lambda name: FakeGenerator())
    freed = []
    monkeypatch.setattr(rs, "free_hf", freed.append)
    monkeypatch.setattr(rs, "install_ollama", lambda: None)
    pulled, removed = [], []
    monkeypatch.setattr(rs, "pull", pulled.append)
    monkeypatch.setattr(rs, "remove", removed.append)
    monkeypatch.setattr(rs, "OUT", tmp_path / "out.json")
    m3, m5, m52 = tmp_path / "m3.json", tmp_path / "m5.json", tmp_path / "m52.json"
    monkeypatch.setattr(ra, "M3_REF", m3)
    monkeypatch.setattr(ra, "M5_REF", m5)
    monkeypatch.setattr(rs, "M52_REF", m52)
    m5.write_text(json.dumps({"stage_b": {"B0_hybrid_top3": {"f1": 0.5}}}), encoding="utf-8")

    def _run(mrr, server, ref=True):
        held = {"validation/answerable": {"selected": {"metrics": {"mrr@10": mrr}}}}
        m3.write_text(json.dumps({"a2_held_out": held}), encoding="utf-8")
        if ref:
            reference(m52)
        monkeypatch.setattr(
            rs, "make_ollama", lambda tag: OllamaGenerator(tag, rs.OLLAMA_URL, opener=server)
        )
        freed.clear()
        code = rs.main()
        out = json.loads(rs.OUT.read_text(encoding="utf-8"))
        out["_freed"] = len(freed)
        return code, out, pulled, removed

    return _run


def gate_mrr(run):
    _, out, _, _ = run(-1.0, FakeOllamaServer(VRAM))
    return out["gates"]["retrieval"]["reproduced"]


def test_retrieval_gate_stops_the_run(run):
    code, out, pulled, _ = run(-1.0, FakeOllamaServer(VRAM))
    assert code == 1 and out["stage_status"]["gate_retrieval"].startswith("FAILED")
    assert "gate_parity" not in out["stage_status"] and not pulled


def test_parity_gate_stops_the_run(run, monkeypatch):
    mrr = gate_mrr(run)

    class Different(FakeGenerator):
        def answer(self, messages):
            return "món999"

    monkeypatch.setattr(rs, "make_hf_generator", lambda name: Different())
    code, out, pulled, _ = run(mrr, FakeOllamaServer(VRAM))
    assert code == 1 and out["stage_status"]["gate_parity"].startswith("FAILED")
    assert out["gates"]["parity"]["identical_rate"] < 0.95 and not pulled


def test_full_run(run):
    mrr = gate_mrr(run)
    server = FakeOllamaServer(VRAM, bad={rs.SYSTEMS["S4"]}, think={rs.SYSTEMS["Q4"]})
    code, out, pulled, removed = run(mrr, server)
    assert code == 0, out["stage_status"]
    assert set(out["stage_status"].values()) == {"OK"}
    assert out["gates"]["parity"]["identical_rate"] == 1.0
    assert out["_freed"] == 1  # P1 released before Ollama loads models
    assert out["gates"]["retrieval"]["same_top3_as_batched_rate"] == 1.0
    assert pulled == list(rs.SYSTEMS.values()) and removed == [rs.SYSTEMS["O9"]]
    # every chat request follows the protocol settings
    assert all(b["think"] is False and b["options"]["temperature"] == 0 for b in server.chat_bodies)
    val = out["validation"]
    assert set(out["per_question"]["validation"]) == set(rs.SYSTEMS)
    assert val["P1"]["n"] == val["O9"]["n"]
    assert val["S4"]["overall_f1"] < val["S2"]["overall_f1"]  # the bad model scores lower
    assert out["ollama"]["think_leaks"]["Q4"] > 0 and out["ollama"]["think_leaks"]["S2"] == 0
    assert out["memory"]["O9"]["size_vram_gib"] == 7.0
    # S2 and Q4 tie (same answers once <think> is stripped) and use the same memory -> S2 by order
    sel = out["selection"]
    assert sel["selected"] in ("S2", "Q4") and sel["fits_4gb"]
    assert set(out["per_question"]["heldout"]) == {sel["selected"]}
    assert out["determinism"]["identical_rate"] == 1.0
    assert out["decision"]["default_ollama_model"] == rs.SYSTEMS[sel["selected"]]
    assert set(out["latency"]) == {"P1", *rs.SYSTEMS}
    rec = next(iter(out["per_question"]["validation"]["S2"].values()))
    assert "question" not in rec and "passages" not in rec


def test_heldout_is_compared_with_stored_p1(run):
    mrr = gate_mrr(run)
    bad = set(rs.SYSTEMS.values())  # every Ollama model names the wrong dish
    code, out, _, _ = run(mrr, FakeOllamaServer(VRAM, bad=bad))
    assert code == 0
    d = out["heldout"]["selected_minus_P1"]["f1"]
    assert d["mean_diff"] < 0 and d["ci95"][1] < 0
    assert (
        out["heldout"]["P1"]["overall_f1"]
        > out["heldout"][out["selection"]["selected"]]["overall_f1"]
    )


def test_missing_reference_fails_load(run, tmp_path):
    (tmp_path / "m52.json").write_text(
        json.dumps({"per_question": {"validation": {"P1": {}}, "heldout": {"P1": {}}}}),
        encoding="utf-8",
    )
    code, out, _, _ = run(-1.0, FakeOllamaServer(VRAM), ref=False)
    assert code == 1 and "no stored P1" in out["stage_status"]["load"]


# ---------------- selection rule ----------------
def pq(scores):
    return {f"q{i}": {"em": s, "f1": s} for i, s in enumerate(scores)}


GROUPS = {f"q{i}": f"g{i}" for i in range(40)}


def test_select_prefers_clear_winner():
    val = {"S4": pq([1.0] * 40), "S2": pq([0.0] * 40), "Q4": pq([0.0] * 40)}
    summ = {c: {"overall_f1": sum(r["f1"] for r in v.values()) / 40} for c, v in val.items()}
    out = rs.select(summ, {"S4": 3 * GIB, "S2": GIB, "Q4": 2 * GIB}, val, GROUPS)
    assert out["selected"] == "S4" and "CI excludes 0" in out["reason"]


def test_select_tie_goes_to_smaller_and_ineligible_is_skipped():
    same = pq([1.0, 0.0] * 20)
    val = {"S4": pq([1.0] * 40), "S2": same, "Q4": same}
    summ = {c: {"overall_f1": sum(r["f1"] for r in v.values()) / 40} for c, v in val.items()}
    out = rs.select(summ, {"S4": 4 * GIB, "S2": 2 * GIB, "Q4": GIB}, val, GROUPS)
    assert out["eligible"] == ["S2", "Q4"]
    assert out["selected"] == "Q4" and "tie" in out["reason"]


def test_select_tie_with_higher_f1_but_more_memory_takes_smaller():
    q4 = pq([1.0, 0.0] * 20)
    s2 = dict(q4)
    s2["q1"] = {"em": 1.0, "f1": 1.0}  # one more correct answer: higher F1, but a tie
    val = {"S4": pq([0.0] * 40), "S2": s2, "Q4": q4}
    summ = {c: {"overall_f1": sum(r["f1"] for r in v.values()) / 40} for c, v in val.items()}
    out = rs.select(summ, {"S4": GIB, "S2": 2 * GIB, "Q4": GIB}, val, GROUPS)
    assert out["ranked"][0] == "S2" and out["selected"] == "Q4"


def test_select_when_nothing_fits():
    val = {c: pq([1.0] * 40) for c in rs.CANDIDATES}
    summ = {c: {"overall_f1": 1.0} for c in rs.CANDIDATES}
    out = rs.select(summ, {"S4": 5 * GIB, "S2": 4 * GIB, "Q4": 6 * GIB}, val, GROUPS)
    assert out["selected"] == "S2" and out["fits_4gb"] is False


def test_vram_limit_is_inclusive():
    val = {c: pq([1.0] * 40) for c in rs.CANDIDATES}
    summ = {c: {"overall_f1": 1.0} for c in rs.CANDIDATES}
    limit = int(rs.VRAM_LIMIT)
    out = rs.select(summ, {"S4": limit, "S2": limit + 1, "Q4": limit + 1}, val, GROUPS)
    assert out["eligible"] == ["S4"]


def test_parity_thresholds():
    ref = {f"q{i}": {"pred": "a", "f1": 1.0} for i in range(100)}
    served = {q: dict(r) for q, r in ref.items()}
    assert rs.parity(served, ref)["passed"]
    for i in range(5):  # 95% identical, F1 down 0.05 -> fails on F1
        served[f"q{i}"] = {"pred": "b", "f1": 0.0}
    out = rs.parity(served, ref)
    assert out["identical_rate"] == 0.95 and not out["passed"]
    served = {q: dict(r) for q, r in ref.items()}
    for i in range(6):  # 94% identical with equal F1 -> fails on identity
        served[f"q{i}"] = {"pred": "A", "f1": 1.0}
    assert not rs.parity(served, ref)["passed"]


def test_job_is_registered():
    import kaggle_job

    job = kaggle_job.get_job("m6_serving")
    assert job.script == "scripts/run_serving.py" and job.gpu
    assert re.fullmatch(r"results/m6_serving\.json", job.outputs[0])
