"""Streamlit demo (M7): rendering, results extraction vs the real files, API client, app."""

import json
from pathlib import Path

import pytest

from vi_rag_agent.demo import client, summary
from vi_rag_agent.demo.render import answer_parts, find_spans, highlight_html, timing_rows

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "results"


# ---------------- highlighting ----------------
def test_whole_answer_is_highlighted_case_insensitively():
    text = "Sông Hồng chảy qua Hà Nội rồi về Nam Định."
    assert find_spans(text, "hà nội") == [(19, 25)]
    assert (
        highlight_html(text, "Hà Nội") == "Sông Hồng chảy qua <mark>Hà Nội</mark> rồi về Nam Định."
    )


def test_list_answer_falls_back_to_its_parts():
    text = "chảy qua Hà Nội, Phú Xuyên rồi về Nam Định"
    assert answer_parts("Hà Nội, Phú Xuyên và Nam Định") == [
        "Hà Nội, Phú Xuyên và Nam Định",
        "Hà Nội",
        "Phú Xuyên",
        "Nam Định",
    ]
    marked = highlight_html(text, "Hà Nội, Phú Xuyên và Nam Định")
    assert marked.count("<mark>") == 3


def test_every_occurrence_and_overlaps_merge():
    assert find_spans("ab ab", "ab") == [(0, 2), (3, 5)]
    assert find_spans("abc", "ab, bc") == [(0, 3)]


def test_html_is_escaped_and_abstention_marks_nothing():
    assert highlight_html("<b>x</b> Hà Nội", "Hà Nội") == "&lt;b&gt;x&lt;/b&gt; <mark>Hà Nội</mark>"
    assert "<mark>" not in highlight_html("Hà Nội", "Hà Nội", abstained=True)
    assert find_spans("Hà Nội", "") == [] and answer_parts("  ") == []


def test_timing_rows():
    assert timing_rows({"retrieval_s": 0.5, "generation_s": 7.3, "total_s": 7.8}) == [
        {"stage": "retrieval", "seconds": 0.5},
        {"stage": "generation", "seconds": 7.3},
    ]


# ---------------- results extraction ----------------
@pytest.mark.parametrize("specs", [summary.RETRIEVAL, summary.ANSWERING, summary.SYSTEMS])
def test_every_dashboard_number_matches_its_results_file(specs):
    rows = summary.rows(specs, RESULTS)
    assert len(rows) == len(specs)
    for spec, row in zip(specs, rows, strict=True):
        data = json.loads((RESULTS / spec.file).read_text(encoding="utf-8"))
        node = data
        for key in spec.path:
            node = node[key]
        assert row["value"] == node[spec.value_key]
        assert row["ci_low"] <= row["value"] <= row["ci_high"]
        assert row["source"].startswith(spec.file)


def test_served_rows_follow_m6():
    r = json.loads((RESULTS / "m6_serving.json").read_text(encoding="utf-8"))
    rows = summary.served_rows(RESULTS)
    selected = [x for x in rows if x["selected"]]
    assert len(selected) == 1 and selected[0]["system"].startswith(r["selection"]["selected"])
    s4 = next(x for x in rows if x["system"].startswith("S4"))
    assert s4["gpu_gib"] == r["memory"]["S4"]["size_vram_gib"]
    assert s4["p50_s"] == r["latency"]["S4"]["p50_s"]
    assert rows[-1]["gpu_gib"] is None  # P1 memory was not measured in M6


def test_headline_uses_the_systems_in_use():
    h = summary.headline(RESULTS)
    assert h["retrieval_mrr"]["value"] == 0.8054
    assert h["rag_f1"]["value"] > h["closed_book_f1"]["value"]


# ---------------- API client ----------------
class Resp:
    def __init__(self, code, body):
        self.status_code, self._body, self.text = code, body, json.dumps(body)

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise client.requests.HTTPError(str(self.status_code))


def test_client_ask_and_errors(monkeypatch):
    sent = {}

    def post(url, json, timeout):
        sent.update(url=url, json=json)
        return Resp(200, {"answer": "x"})

    monkeypatch.setattr(client.requests, "post", post)
    assert client.ask("http://api:8000/", "q") == {"answer": "x"}
    assert sent == {"url": "http://api:8000/ask", "json": {"question": "q"}}
    monkeypatch.setattr(client.requests, "post", lambda *a, **k: Resp(503, {"detail": "down"}))
    with pytest.raises(client.ApiError, match="503: down"):
        client.ask("http://api:8000", "q")

    def refused(*a, **k):
        raise client.requests.ConnectionError("refused")

    monkeypatch.setattr(client.requests, "post", refused)
    monkeypatch.setattr(client.requests, "get", refused)
    with pytest.raises(client.ApiError, match="not reachable"):
        client.ask("http://api:8000", "q")
    with pytest.raises(client.ApiError, match="not reachable"):
        client.health("http://api:8000")


# ---------------- the Streamlit app ----------------
APP = str(ROOT / "app" / "streamlit_app.py")
HEALTH = {"backend": "fake", "model": "m", "passages": 5317, "version": "1.1.0"}
ANSWER = {
    "question": "Sông Hồng chảy qua những tỉnh nào?",
    "answer": "Hà Nội",
    "abstained": False,
    "passages": [{"rank": i, "id": f"p{i}", "text": "chảy qua Hà Nội"} for i in (1, 2, 3)],
    "backend": "fake",
    "model": "m",
    "timings": {"retrieval_s": 0.4, "generation_s": 7.4, "total_s": 7.8},
}


@pytest.fixture
def app(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("RESULTS_DIR", str(RESULTS))
    monkeypatch.setattr(client, "health", lambda base, timeout=5.0: HEALTH)
    monkeypatch.setattr(client, "ask", lambda base, q, timeout=300.0: dict(ANSWER, question=q))
    return AppTest.from_file(APP, default_timeout=30)


def test_app_answers_a_sample_question(app):
    app.run()
    assert not app.exception
    assert "API ready" in app.success[0].value
    app.button(key="sample0").click().run()
    assert not app.exception
    markdown = " ".join(m.value for m in app.markdown)
    assert "### Hà Nội" in markdown and "<mark>Hà Nội</mark>" in markdown
    assert app.metric[0].value == "7.80 s"


def test_app_shows_abstention(app, monkeypatch):
    monkeypatch.setattr(
        client,
        "ask",
        lambda base, q, timeout=300.0: dict(ANSWER, answer="không có câu trả lời", abstained=True),
    )
    app.run()
    app.button(key="sample3").click().run()
    assert not app.exception and "abstained" in app.warning[0].value


def test_app_reports_api_down(app, monkeypatch):
    def down(base, timeout=5.0):
        raise client.ApiError("API not reachable at http://x")

    monkeypatch.setattr(client, "health", down)
    app.run()
    assert not app.exception and "not reachable" in app.error[0].value


def test_results_page_renders(app):
    app.run()
    app.switch_page("results.py")
    app.run()
    assert not app.exception
    labels = [m.label for m in app.metric]
    assert "Retrieval MRR@10 (validation)" in labels
    assert app.metric[0].value == "0.805"
