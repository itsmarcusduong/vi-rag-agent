"""Render the M5.2 report and README tables from results/m52_search.json (no number typed by hand).

Usage: ``python scripts/report_m52.py``. ``tests/test_reports.py`` checks that the report tables
appear verbatim in ``docs/reports/v0.7.0.md`` and the README table in ``README.md``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from report_m5 import ci, diff_cell, f3, table  # noqa: E402
from report_m51 import pct  # noqa: E402

RESULTS = Path("results/m52_search.json")
NAMES = {
    "P1": "P1 plain RAG + abstention (top-3)",
    "C6": "C6 plain RAG, top-6 (control)",
    "A2": "A2 forced model-written search",
    "A3": "A3 agent from top-1",
}


def quality_table(r: dict, split: str, systems: tuple[str, ...]) -> str:
    rows = []
    for name in systems:
        v = r[split][name]
        rows.append(
            [
                NAMES[name],
                f"{f3(v['overall_f1'])} {ci(v['overall_f1_ci95'])}",
                f3(v["answerable_f1"]),
                pct(v["abstention_rate_unanswerable"]),
                pct(v["false_abstention_rate"]),
                f"{pct(v['gold_before_rate'])} -> {pct(v['gold_after_rate'])}",
                pct(v["grounded_rate"]),
            ]
        )
    label = {"validation": "Validation", "heldout": "Held-out"}[split]
    header = [
        f"{label} ({r[split]['P1']['n']:,} questions)",
        "overall F1 [95% CI]",
        "answerable F1",
        "abstains on unanswerable",
        "abstains on answerable",
        "gold passage shown (before -> after search)",
        "grounded (auto)",
    ]
    return table(header, rows)


def paired_table(r: dict) -> str:
    v = r["validation"]
    rows = [
        [f"{name} - P1, validation", diff_cell(v["paired_vs_P1"][name]["f1"])]
        for name in ("C6", "A2", "A3")
    ]
    rows.append(["A2 - C6, validation", diff_cell(v["a2_minus_c6"]["f1"])])
    rows.append(["A3 - A2, validation (selection)", diff_cell(r["selection"]["a3_minus_a2"])])
    rows.append(
        [
            f"{r['decision']['selected']} - P1, held-out (decision)",
            diff_cell(r["decision"]["minus_p1_overall_f1"]),
        ]
    )
    return table(["Comparison", "Δ overall F1 [95% CI]"], rows)


def cost_table(r: dict) -> str:
    rows = []
    for name in ("P1", "C6", "A2", "A3"):
        v = r["validation"][name]
        lat = r["latency"].get(name)
        rows.append(
            [
                NAMES[name],
                f"{v['mean_calls']:.2f}",
                pct(v["searched_rate"]),
                f"{v['mean_tokens']:.1f}",
                pct(v.get("query_valid_rate", v.get("valid_format_rate"))),
                f"{lat['p50_s']:.2f}" if lat else "not measured",
                f"{lat['p95_s']:.2f}" if lat else "not measured",
            ]
        )
    header = [
        "System (validation; latency on 200 questions, batch 1)",
        "LLM calls / q",
        "questions with a search",
        "tokens / q",
        "valid output format",
        "p50 s",
        "p95 s",
    ]
    return table(header, rows)


def tables(r: dict) -> list[str]:
    return [
        quality_table(r, "validation", ("P1", "C6", "A2", "A3")),
        quality_table(r, "heldout", ("P1", r["decision"]["selected"])),
        paired_table(r),
        cost_table(r),
    ]


def readme_tables(r: dict) -> list[str]:
    rows = []
    for name in ("P1", "C6", "A2", "A3"):
        v, lat = r["validation"][name], r["latency"].get(name)
        rows.append(
            [
                NAMES[name],
                f"{f3(v['overall_f1'])} {ci(v['overall_f1_ci95'])}",
                pct(v["gold_after_rate"]),
                pct(v["searched_rate"]),
                f"{lat['p50_s']:.2f}" if lat else "not measured",
            ]
        )
    header = [
        f"Validation ({r['validation']['P1']['n']:,}, incl. unanswerable)",
        "overall F1 [95% CI]",
        "gold passage shown",
        "questions with a search",
        "p50 s",
    ]
    return [table(header, rows)]


def main() -> int:
    r = json.loads(RESULTS.read_text(encoding="utf-8"))
    print("\n\n".join(tables(r)))
    print("\n<!-- README -->\n")
    print("\n\n".join(readme_tables(r)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
