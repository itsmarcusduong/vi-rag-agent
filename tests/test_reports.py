"""Report tables must be exactly what the report scripts print from the results files."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).parents[1]
_spec = importlib.util.spec_from_file_location("report_m5", ROOT / "scripts" / "report_m5.py")
report_m5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report_m5)


def test_m5_report_tables_match_results():
    results = json.loads((ROOT / "results" / "m5_generation.json").read_text(encoding="utf-8"))
    report = (ROOT / "docs" / "reports" / "v0.5.0.md").read_text(encoding="utf-8")
    for table in report_m5.tables(results):
        assert table in report


def test_m5_tables_change_when_results_change():
    results = json.loads((ROOT / "results" / "m5_generation.json").read_text(encoding="utf-8"))
    report = (ROOT / "docs" / "reports" / "v0.5.0.md").read_text(encoding="utf-8")
    results["heldout"]["hybrid_top3"]["f1"] += 0.01
    assert any(table not in report for table in report_m5.tables(results))


def test_m5_readme_tables_match_results():
    results = json.loads((ROOT / "results" / "m5_generation.json").read_text(encoding="utf-8"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for table in report_m5.readme_tables(results):
        assert table in readme


_spec51 = importlib.util.spec_from_file_location("report_m51", ROOT / "scripts" / "report_m51.py")
report_m51 = importlib.util.module_from_spec(_spec51)
_spec51.loader.exec_module(report_m51)


def _m51():
    load = lambda name: json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))  # noqa: E731
    return load("m51_agent.json"), load("m51_faithfulness.json")


def test_m51_report_and_readme_tables_match_results():
    r, f = _m51()
    report = (ROOT / "docs" / "reports" / "v0.6.0.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for table in report_m51.tables(r, f):
        assert table in report
    for table in report_m51.readme_tables(r, f):
        assert table in readme


def test_m51_tables_change_when_results_change():
    r, f = _m51()
    report = (ROOT / "docs" / "reports" / "v0.6.0.md").read_text(encoding="utf-8")
    f["systems"]["A1"]["supported"] -= 1
    assert any(table not in report for table in report_m51.tables(r, f))


_spec52 = importlib.util.spec_from_file_location("report_m52", ROOT / "scripts" / "report_m52.py")
report_m52 = importlib.util.module_from_spec(_spec52)
_spec52.loader.exec_module(report_m52)


def test_m52_report_and_readme_tables_match_results():
    r = json.loads((ROOT / "results" / "m52_search.json").read_text(encoding="utf-8"))
    report = (ROOT / "docs" / "reports" / "v0.7.0.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for table in report_m52.tables(r):
        assert table in report
    for table in report_m52.readme_tables(r):
        assert table in readme


_spec6 = importlib.util.spec_from_file_location("report_m6", ROOT / "scripts" / "report_m6.py")
report_m6 = importlib.util.module_from_spec(_spec6)
_spec6.loader.exec_module(report_m6)


def test_m6_report_and_readme_tables_match_results():
    r = json.loads((ROOT / "results" / "m6_serving.json").read_text(encoding="utf-8"))
    report = (ROOT / "docs" / "reports" / "v1.0.0.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for table in report_m6.tables(r):
        assert table in report
    for table in report_m6.readme_tables(r):
        assert table in readme


def test_m6_default_model_is_the_selected_one():
    from vi_rag_agent.service.build import DEFAULT_OLLAMA_MODEL

    r = json.loads((ROOT / "results" / "m6_serving.json").read_text(encoding="utf-8"))
    assert r["decision"]["default_ollama_model"] == DEFAULT_OLLAMA_MODEL
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert compose.count(f"OLLAMA_MODEL:-{DEFAULT_OLLAMA_MODEL}") == 2
