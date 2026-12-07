"""End-to-end test of scripts/run_search.py (M5.2) on synthetic data with a fake model (no GPU)."""

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("langgraph")

from test_run_agent import (  # noqa: E402
    FakeGenerator,
    fake_bench,
    fake_encode_all,
    fake_query_encoder,
)
from vi_rag_agent.agent import parse_query  # noqa: E402
from vi_rag_agent.generation import SYSTEM_QUERY  # noqa: E402

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location("run_search", SCRIPTS / "run_search.py")
rs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rs)
ra = rs.ra


class SearchGenerator(FakeGenerator):
    """Adds the A2 query step: 'TÌM: <city>' (or an unprefixed line when told to misbehave)."""

    def __init__(self, bad_queries=False):
        super().__init__()
        self.bad_queries = bad_queries

    def answer(self, messages):
        if messages[0]["content"] == SYSTEM_QUERY:
            city = re.search(r"thành\d+", messages[1]["content"].split("Câu hỏi:")[1]).group(0)
            return city if self.bad_queries else f"TÌM: {city}"
        return super().answer(messages)


@pytest.fixture
def run(tmp_path, monkeypatch):
    for mod in (ra, rs):
        monkeypatch.setattr(mod, "device", lambda: "cpu")
        monkeypatch.setattr(mod, "gpu_name", lambda: None)
        monkeypatch.setattr(mod, "git_commit", lambda: "test")
    monkeypatch.setattr(ra, "load_viquad", fake_bench)
    monkeypatch.setattr(ra, "encode_all", fake_encode_all)
    monkeypatch.setattr(rs, "make_query_encoder", fake_query_encoder)
    gen = {"bad": False}
    monkeypatch.setattr(rs, "make_generator", lambda name: SearchGenerator(gen["bad"]))
    monkeypatch.setattr(rs, "OUT", tmp_path / "out.json")
    m3, m51 = tmp_path / "m3.json", tmp_path / "m51.json"
    monkeypatch.setattr(ra, "M3_REF", m3)
    monkeypatch.setattr(rs, "M51_REF", m51)

    def _run(mrr, f1, bad_queries=False):
        gen["bad"] = bad_queries
        held = {"validation/answerable": {"selected": {"metrics": {"mrr@10": mrr}}}}
        m3.write_text(json.dumps({"a2_held_out": held}), encoding="utf-8")
        m51.write_text(json.dumps({"validation": {"P1": {"overall_f1": f1}}}), encoding="utf-8")
        code = rs.main()
        return code, json.loads(rs.OUT.read_text(encoding="utf-8"))

    return _run


def full_run(run, **kw):
    _, first = run(-1.0, -1.0, **kw)
    mrr = first["gates"]["retrieval"]["reproduced"]
    _, second = run(mrr, -1.0, **kw)
    return run(mrr, second["gates"]["generation"]["reproduced_overall_f1"], **kw)


def test_gates_stop_the_run(run):
    code, out = run(-1.0, -1.0)
    assert code == 1 and out["stage_status"]["gate_retrieval"].startswith("FAILED")
    code, out = run(out["gates"]["retrieval"]["reproduced"], -1.0)
    assert code == 1 and out["stage_status"]["gate_generation"].startswith("FAILED")
    assert "validation" not in out["stage_status"]


def test_full_pipeline(run):
    code, out = full_run(run)
    assert code == 0, out["stage_status"]
    assert set(out["stage_status"].values()) == {"OK"}
    val = out["per_question"]["validation"]
    assert set(val) == {"P1", "C6", "A2", "A3"}

    # C6 reads 6 passages, no search; A2: 2 calls, 1 search, 3 + 3 passages, valid queries
    assert all(len(r["shown"]) == 6 and r["searches"] == 0 for r in val["C6"].values())
    assert all(r["calls"] == 2 and r["searches"] == 1 for r in val["A2"].values())
    assert all(len(r["shown"]) == 6 and r["query"].startswith("thành") for r in val["A2"].values())
    assert out["validation"]["A2"]["query_valid_rate"] == 1.0
    # A3 starts from 1 passage and searches once (fake agent), so it sees 1 + 3 passages
    assert all(len(r["shown"]) == 4 and r["searches"] == 1 for r in val["A3"].values())
    assert out["validation"]["A3"]["searched_rate"] == 1.0
    # gold passage shown: never lost by searching
    for name in ("A2", "A3"):
        assert all(r["gold_after"] or not r["gold_before"] for r in val[name].values())
    assert out["validation"]["P1"]["gold_before_rate"] == out["validation"]["P1"]["gold_after_rate"]

    assert set(out["validation"]["paired_vs_P1"]) == {"C6", "A2", "A3"}
    assert set(out["latency"]) == {"P1", "A2", "A3"}
    sel = out["selection"]["selected"]
    assert sel in ("A2", "A3")
    assert set(out["per_question"]["heldout"]) == {"P1", sel}
    assert out["decision"]["selected"] == sel
    assert out["decision"]["replaces_p1"] is False  # fake answers are perfect: a tie with P1
    a2 = next(iter(val["A2"].values()))
    assert {"query", "query_valid", "gold_before", "gold_after"} <= set(a2)
    assert "question" not in a2 and "passages" not in a2


def test_invalid_query_output_falls_back_and_is_counted(run):
    code, out = full_run(run, bad_queries=True)
    assert code == 0
    assert out["validation"]["A2"]["query_valid_rate"] == 0.0
    assert all(
        r["query"].startswith("thành") for r in out["per_question"]["validation"]["A2"].values()
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("TÌM: phở Hà Nội", ("phở Hà Nội", True)),
        ("phở Hà Nội\nthêm", ("phở Hà Nội", False)),
        ("TRẢ LỜI: phở", ("phở", False)),
        ("", ("câu hỏi gốc", False)),
        ("TÌM:   ", ("TÌM:", False)),
    ],
)
def test_parse_query(text, expected):
    assert parse_query(text, "câu hỏi gốc") == expected


def pq(scores):
    return {f"q{i}": {"em": s, "f1": s} for i, s in enumerate(scores)}


GROUPS = {f"q{i}": f"p{i}" for i in range(40)}
LAT = {"A2": {"p50_s": 3.0}, "A3": {"p50_s": 2.0}}


def test_select_variant_rules():
    low, high = pq([0.0] * 40), pq([1.0] * 40)
    assert rs.select_variant({"A2": high, "A3": low}, LAT, GROUPS)[0] == "A2"
    assert rs.select_variant({"A2": low, "A3": high}, LAT, GROUPS)[0] == "A3"
    base = [0.5] * 20 + [0.7] * 20
    tied = list(base)
    tied[0] += 0.2
    tied[1] -= 0.1
    chosen, reason, d = rs.select_variant({"A2": pq(tied), "A3": pq(base)}, LAT, GROUPS)
    assert chosen == "A3" and "tie" in reason  # A2 slightly higher but tied: A3 is faster


class OtherCityQuery(SearchGenerator):
    """A2 asks about the next city, so the search must use the model's query to find it."""

    def answer(self, messages):
        if messages[0]["content"] == SYSTEM_QUERY:
            n = int(re.search(r"thành(\d+)", messages[1]["content"].split("Câu hỏi:")[1]).group(1))
            return f"TÌM: thành{n + 1}"
        return super().answer(messages)


def test_a2_searches_with_the_model_query_and_skips_shown(run, monkeypatch):
    monkeypatch.setattr(rs, "make_generator", lambda name: OtherCityQuery())
    code, out = full_run(run)
    assert code == 0
    corpus = fake_bench().corpus
    for r in out["per_question"]["validation"]["A2"].values():
        assert len(set(r["shown"])) == len(r["shown"]) == 6  # no passage shown twice
        assert r["query"] in corpus[r["shown"][3]]  # first new passage answers the model's query


def test_gold_before_is_measured_on_the_initial_passages(run, monkeypatch):
    monkeypatch.setattr(rs, "A3_START", 0)  # A3 starts with nothing, then searches
    code, out = full_run(run)
    assert code == 0
    v = out["validation"]["A3"]
    assert v["gold_before_rate"] == 0.0 and v["gold_after_rate"] == 1.0


@pytest.mark.parametrize("chosen", ["A2", "A3"])
def test_heldout_runs_the_selected_variant(run, monkeypatch, chosen):
    monkeypatch.setattr(rs, "select_variant", lambda val, lat, groups: (chosen, "forced", {}))
    code, out = full_run(run)
    assert code == 0 and set(out["per_question"]["heldout"]) == {"P1", chosen}
    calls = {r["calls"] for r in out["per_question"]["heldout"][chosen].values()}
    assert calls == {2}  # A2: query + answer; the fake A3: one search request + answer
    searched = out["heldout"][chosen]
    assert searched["mean_searches"] == 1.0
    if chosen == "A2":
        assert "query_valid_rate" in searched
    else:
        assert "query_valid_rate" not in searched
