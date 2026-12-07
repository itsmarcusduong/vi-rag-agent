"""Render the M5.1 report and README tables from the results files (no number typed by hand).

Usage: ``python scripts/report_m51.py``. ``tests/test_reports.py`` checks that the report tables
appear verbatim in ``docs/reports/v0.6.0.md`` and the README tables in ``README.md``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from report_m5 import ci, diff_cell, f3, table  # noqa: E402

RESULTS = Path("results/m51_agent.json")
FAITH = Path("results/m51_faithfulness.json")
SPLIT_NAMES = {"validation": "Validation", "heldout": "Held-out"}
NAMES = {"P0": "P0 plain RAG (M5)", "P1": "P1 + abstention", "A1": "A1 agent (LangGraph)"}


def pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def quality_table(r: dict, split: str) -> str:
    rows = []
    for name in ("P0", "P1", "A1"):
        v = r[split].get(name)
        if not v:
            continue
        rows.append(
            [
                NAMES[name],
                f"{f3(v['overall_f1'])} {ci(v['overall_f1_ci95'])}",
                f3(v["overall_em"]),
                f"{f3(v['answerable_f1'])} {ci(v['answerable_f1_ci95'])}",
                pct(v.get("abstention_rate_unanswerable")),
                pct(v.get("false_abstention_rate")),
                pct(v.get("grounded_rate")),
            ]
        )
    header = [
        f"{SPLIT_NAMES[split]} ({r[split]['P1']['n']:,} questions)",
        "overall F1 [95% CI]",
        "overall EM",
        "answerable F1 [95% CI]",
        "abstains on unanswerable",
        "abstains on answerable",
        "grounded (auto)",
    ]
    return table(header, rows)


def cost_table(r: dict) -> str:
    rows = []
    for name in ("P0", "P1", "A1"):
        v, lat = r["validation"][name], r["latency"][name]
        rows.append(
            [
                NAMES[name],
                f"{v['mean_calls']:.2f}",
                f"{v['mean_searches']:.2f}",
                f"{v['mean_tokens']:.1f}",
                pct(v.get("valid_format_rate")),
                f"{lat['p50_s']:.2f}",
                f"{lat['p95_s']:.2f}",
            ]
        )
    header = [
        "System (validation; latency on 200 questions, batch 1)",
        "LLM calls / q",
        "searches / q",
        "tokens / q",
        "valid agent format",
        "p50 s",
        "p95 s",
    ]
    return table(header, rows)


def paired_table(r: dict) -> str:
    rows = []
    for label, d in (
        ("P1 - P0, validation", r["selection"]["p1_minus_p0"]),
        ("A1 - P1, validation", r["validation"]["a1_vs_selected"]["f1"]),
        ("A1 - P1, held-out (decision)", r["decision"]["a1_minus_plain_overall_f1"]),
    ):
        rows.append([label, diff_cell(d), f"{d['better']} / {d['worse']} / {d['tied']}"])
    return table(["Comparison", "Δ overall F1 [95% CI]", "better / worse / tied"], rows)


def faithfulness_table(f: dict) -> str:
    rows = []
    for name in ("P1", "A1"):
        s = f["systems"][name]
        rows.append(
            [
                NAMES[name],
                str(s["n"]),
                str(s["supported"]),
                str(s["partial"]),
                str(s["unsupported"]),
                f"{pct(s['supported_rate'])} [{pct(s['supported_ci95'][0])}, "
                f"{pct(s['supported_ci95'][1])}]",
            ]
        )
    header = [
        "Held-out answers (human, blind)",
        "n",
        "supported",
        "partial",
        "unsupported",
        "supported [Wilson 95% CI]",
    ]
    return table(header, rows)


def tables(r: dict, f: dict) -> list[str]:
    return [
        quality_table(r, "validation"),
        quality_table(r, "heldout"),
        paired_table(r),
        cost_table(r),
        faithfulness_table(f),
    ]


def readme_tables(r: dict, f: dict) -> list[str]:
    rows = []
    for name in ("P1", "A1"):
        v, lat = r["heldout"][name], r["latency"][name]
        s = f["systems"][name]
        rows.append(
            [
                NAMES[name] + (" (selected)" if name == r["selection"]["selected_plain"] else ""),
                f"{f3(v['overall_f1'])} {ci(v['overall_f1_ci95'])}",
                f3(v["answerable_f1"]),
                pct(v.get("abstention_rate_unanswerable")),
                f"{r['validation'][name]['mean_searches']:.2f}",
                f"{lat['p50_s']:.2f}",
                pct(s["supported_rate"]),
            ]
        )
    header = [
        f"Held-out ({r['heldout']['P1']['n']:,}, incl. unanswerable)",
        "overall F1 [95% CI]",
        "answerable F1",
        "abstains on unanswerable",
        "searches / q",
        "p50 s",
        "human: supported",
    ]
    return [table(header, rows)]


def main() -> int:
    r = json.loads(RESULTS.read_text(encoding="utf-8"))
    f = json.loads(FAITH.read_text(encoding="utf-8"))
    print("\n\n".join(tables(r, f)))
    print("\n<!-- README -->\n")
    print("\n\n".join(readme_tables(r, f)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
