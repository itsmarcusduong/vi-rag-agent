"""End-to-end test of scripts/run_agent.py on synthetic data with a fake model (no GPU)."""

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("langgraph")

from vi_rag_agent.data import build_benchmark  # noqa: E402
from vi_rag_agent.generation import SYSTEM_AGENT, SYSTEM_RAG, SYSTEM_RAG_ABSTAIN  # noqa: E402

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location("run_agent", SCRIPTS / "run_agent.py")
ra = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ra)

N = 24


def records(idx, offset, unanswerable_too=True):
    out = []
    for j, i in enumerate(idx):
        ctx = f"Bài {i} kể rằng thành{i} nổi tiếng với món{i} ngon."
        base = {"title": f"T{i}", "context": ctx, "plausible_answers": None}
        out.append(
            base
            | {
                "id": str(offset + 3 * j),
                "question": f"thành{i} nổi tiếng với món gì?",
                "is_impossible": False,
                "answers": {"text": [f"món{i}"]},
            }
        )
        if unanswerable_too:
            out.append(
                base
                | {
                    "id": str(offset + 3 * j + 1),
                    "question": f"thành{i} có bao nhiêu sông?",
                    "is_impossible": True,
                    "answers": {"text": []},
                }
            )
    return out


def fake_bench():
    return build_benchmark(
        {
            "train": records(range(0, 8), 0),
            "validation": records(range(8, 16), 100),
            # like the HF mirror: no answers; passages 4..7 shared with train
            "test": [
                r | {"answers": None, "is_impossible": False}
                for r in records(list(range(4, 8)) + list(range(16, 24)), 200, False)
            ],
        }
    )


def vec(text):
    rng = np.random.default_rng(int(re.findall(r"thành(\d+)", text)[0]))
    v = rng.normal(size=16)
    return v / np.linalg.norm(v)


def fake_encode_all(spec, passages, queries):
    p = np.stack([vec(t) for t in passages])
    return p, {n: np.stack([vec(t) for t in ts]) for n, ts in queries.items()}, {"dim": 16}


def fake_query_encoder(spec):
    return lambda texts: np.stack([vec(t) for t in texts])


class FakeGenerator:
    """P0 reads passage [1]; P1 also abstains on 'sông' questions; A1 searches, then answers."""

    revision = "fake-sha"
    load_s = 0.0

    def __init__(self):
        self.calls = []

    def answer(self, messages):
        system = messages[0]["content"]
        text = "\n".join(m["content"] for m in messages[1:])
        question = messages[1]["content"].split("Câu hỏi:")[1]
        first = re.search(r"\[1\][^\n]*?(món\d+)", messages[1]["content"])
        if system == SYSTEM_RAG:
            return first.group(1) if first else "không rõ"
        if system == SYSTEM_RAG_ABSTAIN:
            if "sông" in question:
                return "không có câu trả lời"
            return first.group(1) if first else "không rõ"
        assert system == SYSTEM_AGENT
        city = re.search(r"thành\d+", question).group(0)
        if messages[-1]["role"] == "user" and len(messages) == 2:
            return f"TÌM: {city}"
        if "sông" in question:
            return "TRẢ LỜI: không có câu trả lời"
        dish = re.search(rf"{city} nổi tiếng với (món\d+)", text)
        return f"TRẢ LỜI: {dish.group(1)}" if dish else "TRẢ LỜI: không có câu trả lời"

    def generate(self, batch, max_new_tokens=48):
        self.calls.append((len(batch), max_new_tokens))
        return [self.answer(m) for m in batch], [3] * len(batch)

    def close(self):
        pass


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(ra, "load_viquad", fake_bench)
    monkeypatch.setattr(ra, "encode_all", fake_encode_all)
    monkeypatch.setattr(ra, "make_query_encoder", fake_query_encoder)
    monkeypatch.setattr(ra, "make_generator", lambda name: FakeGenerator())
    monkeypatch.setattr(ra, "device", lambda: "cpu")
    monkeypatch.setattr(ra, "gpu_name", lambda: None)
    monkeypatch.setattr(ra, "git_commit", lambda: "test")
    monkeypatch.setattr(ra, "OUT", tmp_path / "out.json")
    m3, m5 = tmp_path / "m3.json", tmp_path / "m5.json"
    monkeypatch.setattr(ra, "M3_REF", m3)
    monkeypatch.setattr(ra, "M5_REF", m5)

    def _run(mrr, f1):
        held = {"validation/answerable": {"selected": {"metrics": {"mrr@10": mrr}}}}
        m3.write_text(json.dumps({"a2_held_out": held}), encoding="utf-8")
        m5.write_text(json.dumps({"stage_b": {"B0_hybrid_top3": {"f1": f1}}}), encoding="utf-8")
        code = ra.main()
        return code, json.loads(ra.OUT.read_text(encoding="utf-8"))

    return _run


def full_run(run):
    _, first = run(-1.0, -1.0)
    mrr = first["gates"]["retrieval"]["reproduced"]
    _, second = run(mrr, -1.0)
    return run(mrr, second["gates"]["generation"]["reproduced_f1"])


def test_gates_stop_before_later_stages(run):
    code, out = run(-1.0, -1.0)
    assert code == 1 and out["stage_status"]["gate_retrieval"].startswith("FAILED")
    assert "gate_generation" not in out["stage_status"]
    code, out = run(out["gates"]["retrieval"]["reproduced"], -1.0)
    assert code == 1 and out["stage_status"]["gate_generation"].startswith("FAILED")
    assert "validation" not in out["stage_status"] and out["per_question"] == {}


def test_full_pipeline(run):
    code, out = full_run(run)
    assert code == 0, out["stage_status"]
    assert set(out["stage_status"].values()) == {"OK"}
    assert out["model_revision"] == "fake-sha"

    s = out["samples"]
    assert (s["validation_answerable"], s["validation_unanswerable"]) == (8, 8)
    # held-out: train articles T0..T3 only (T4..T7 share passages with test)
    assert (s["heldout_answerable"], s["heldout_unanswerable"]) == (4, 4)
    assert s["pools"]["train_articles_excluded"] == 4

    v = out["validation"]
    # P0 never abstains: right on answerable, 0 on unanswerable
    assert v["P0"]["answerable_f1"] == 1.0 and v["P0"]["abstention_rate_unanswerable"] == 0.0
    assert v["P0"]["overall_f1"] == 0.5
    # P1 abstains exactly on unanswerable questions
    assert v["P1"]["overall_f1"] == 1.0 and v["P1"]["false_abstention_rate"] == 0.0
    assert out["selection"]["selected_plain"] == "P1"
    # A1 searches once per question, answers right, all outputs prefixed
    assert v["A1"]["overall_f1"] == 1.0 and v["A1"]["mean_searches"] == 1.0
    assert v["A1"]["mean_calls"] == 2.0 and v["A1"]["valid_format_rate"] == 1.0
    assert v["A1"]["grounded_rate"] == 1.0 and v["P1"]["grounded_rate"] == 1.0

    # held-out runs only the selected plain system and A1
    assert set(out["per_question"]["heldout"]) == {"P1", "A1"}
    assert all(q.startswith("train:") for q in out["per_question"]["heldout"]["A1"])
    a1 = out["per_question"]["heldout"]["A1"]
    assert all(len(r["shown"]) == 6 for r in a1.values())  # 3 initial + 3 from the search

    # latency: three systems, every subset question timed
    assert set(out["latency"]) == {"P0", "P1", "A1"}
    assert len(out["latency"]["A1"]["per_question_s"]) == 16

    d = out["decision"]
    assert d["selected_plain"] == "P1" and d["a1_better"] is False  # tie: both perfect
    assert d["agent_adopted"] is False
    assert set(out["faithfulness_sample"]) == {"P1", "A1"}
    assert all(not a1[q]["abstained"] for q in out["faithfulness_sample"]["A1"])
    # no dataset text in the per-question records
    assert set(next(iter(a1.values()))) == {
        "pred",
        "abstained",
        "em",
        "f1",
        "grounded",
        "tokens",
        "calls",
        "searches",
        "shown",
        "valid_format",
    }


def test_samples_follow_the_protocol_order(run, monkeypatch):
    monkeypatch.setattr(ra, "N_VAL_ANS", 3)
    monkeypatch.setattr(ra, "N_VAL_UN", 2)
    monkeypatch.setattr(ra, "N_HELD_ANS", 2)
    monkeypatch.setattr(ra, "N_HELD_UN", 2)
    monkeypatch.setattr(ra, "N_LATENCY", 2)
    monkeypatch.setattr(ra, "M5_VAL_N", 5)
    _, out = full_run(run)
    bench = fake_bench()
    golds = {**bench.answers["validation"], **bench.answers["train"]}
    rng0 = np.random.default_rng(0)
    m5_val = ra.sample_ids(
        [q for q, a in bench.answerable["validation"].items() if a and golds.get(q)], 5, rng0
    )
    m5_held = ra.sample_ids(ra.heldout_pool(bench, golds)[0], ra.M5_HELD_N, rng0)
    rng = np.random.default_rng(51)
    val_ans = ra.sample_ids(m5_val, 3, rng)
    val_un = ra.sample_ids([q for q, a in bench.answerable["validation"].items() if not a], 2, rng)
    held_ans = ra.sample_ids(m5_held, 2, rng)
    held_un = ra.sample_ids(ra.heldout_pool(bench, golds, answerable=False)[0], 2, rng)
    assert sorted(out["per_question"]["validation"]["P1"]) == sorted(val_ans + val_un)
    assert sorted(out["per_question"]["heldout"]["A1"]) == sorted(held_ans + held_un)
    lat = ra.sample_ids(sorted(val_ans + val_un), 2, rng)
    assert sorted(out["latency"]["P0"]["per_question_s"]) == lat


def test_summarise_components():
    golds = {"a": ["x"], "b": ["y"], "c": []}
    pq = {
        "a": {"em": 1.0, "f1": 1.0, "abstained": False, "grounded": True},
        "b": {"em": 0.0, "f1": 0.0, "abstained": True, "grounded": None},
        "c": {"em": 1.0, "f1": 1.0, "abstained": True, "grounded": None},
    }
    for r in pq.values():
        r.update(tokens=2, calls=1, searches=0)
    s = ra.summarise(pq, golds, {q: q for q in pq})
    assert s["overall_f1"] == round(2 / 3, 4) and s["answerable_f1"] == 0.5
    assert s["false_abstention_rate"] == 0.5 and s["abstention_rate_unanswerable"] == 1.0
    assert s["n_answered"] == 1 and s["grounded_rate"] == 1.0


@pytest.mark.parametrize(
    ("ci", "p50_agent", "p50_plain", "adopted"),
    [
        ([0.01, 0.05], 2.0, 1.0, True),  # better, exactly at the 2x limit
        ([0.01, 0.05], 2.01, 1.0, False),  # better but too slow
        ([-0.01, 0.05], 1.0, 1.0, False),  # tie
        ([0.01, 0.05], None, 1.0, False),  # latency missing
        ([0.01, 0.05], 1.0, 0.0, False),  # plain latency zero: ratio undefined
    ],
)
def test_decide(ci, p50_agent, p50_plain, adopted):
    d = ra.decide({"ci95": ci, "mean_diff": 0.03}, p50_agent, p50_plain)
    assert d["agent_adopted"] is adopted


class SearchOnlyAnswer(FakeGenerator):
    """A1 answers with the dish of passage [4], which only the search showed."""

    def answer(self, messages):
        if messages[0]["content"] == SYSTEM_AGENT and len(messages) > 2:
            dish = re.search(r"\[4\][^\n]*?(món\d+)", messages[-1]["content"])
            return f"TRẢ LỜI: {dish.group(1)}"
        return super().answer(messages)


def test_groundedness_uses_passages_found_by_search(run, monkeypatch):
    monkeypatch.setattr(ra, "make_generator", lambda name: SearchOnlyAnswer())
    code, out = full_run(run)
    assert code == 0
    a1 = out["per_question"]["validation"]["A1"]
    answered = [r for r in a1.values() if not r["abstained"]]
    assert answered and all(r["grounded"] is True for r in answered)
    assert out["validation"]["A1"]["answerable_f1"] < 1.0  # these answers are wrong but grounded
