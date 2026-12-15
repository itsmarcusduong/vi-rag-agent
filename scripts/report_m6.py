"""Render the M6 report and README tables from results/m6_serving.json (no number typed by hand).

Usage: ``python scripts/report_m6.py``. ``tests/test_reports.py`` checks that the report tables
appear verbatim in ``docs/reports/v1.0.0.md`` and the README table in ``README.md``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from report_m5 import ci, diff_cell, f3, table  # noqa: E402
from report_m51 import pct  # noqa: E402
from run_generation import contains_zero  # noqa: E402

RESULTS = Path("results/m6_serving.json")
ORDER = ("P1", "O9", "S4", "S2", "Q4")


def name(r: dict, s: str) -> str:
    model = r["systems"][s]
    return f"{s} {model} (HF, NF4)" if s == "P1" else f"{s} {model} (Ollama)"


def gib(r: dict, s: str) -> str:
    m = r["memory"].get(s)
    return f"{m['size_vram_gib']:.2f}" if m else "not measured"


def fits(r: dict, s: str) -> str:
    m = r["memory"].get(s)
    if not m:
        return "no (needs about 12 GB)"
    return "yes" if m["size_vram_bytes"] <= r["memory"]["limit_bytes"] else "no"


def gates_table(r: dict) -> str:
    g = r["gates"]
    rows = [
        [
            "Retrieval (service retriever, validation MRR@10)",
            f"{g['retrieval']['target']:.4f}",
            f"{g['retrieval']['reproduced']:.4f}; same top-3 as batched "
            f"{pct(g['retrieval']['same_top3_as_batched_rate'])}",
        ],
        [
            f"Serving parity (P1 through the service, {g['parity']['n']} questions)",
            f">= {pct(g['parity']['min_identical'])} identical, F1 within "
            f"{g['parity']['f1_tolerance']}",
            f"{pct(g['parity']['identical_rate'])} identical; F1 "
            f"{f3(g['parity']['overall_f1_served'])} vs {f3(g['parity']['overall_f1_reference'])}",
        ],
    ]
    return table(["Gate", "Rule", "Result"], rows)


def validation_table(r: dict) -> str:
    rows = []
    for s in ORDER:
        v, lat = r["validation"][s], r["latency"][s]
        rows.append(
            [
                name(r, s),
                f"{f3(v['overall_f1'])} {ci(v['overall_f1_ci95'])}",
                f3(v["answerable_f1"]),
                pct(v["abstention_rate_unanswerable"]),
                pct(v["false_abstention_rate"]),
                pct(v["grounded_rate"]),
                gib(r, s),
                fits(r, s),
                f"{lat['p50_s']:.2f} / {lat['p95_s']:.2f}",
            ]
        )
    header = [
        f"Validation ({r['validation']['P1']['n']:,} questions)",
        "overall F1 [95% CI]",
        "answerable F1",
        "abstains on unanswerable",
        "abstains on answerable",
        "grounded (auto)",
        "GPU memory GiB",
        "fits 3.5 GiB",
        "latency p50 / p95 s (T4)",
    ]
    return table(header, rows)


def paired_table(r: dict) -> str:
    p = r["validation"]["paired"]
    rows = [
        [f"{k.replace('_minus_', ' - ')}, validation", diff_cell(v["f1"])] for k, v in p.items()
    ]
    b = r["selection"].get("best_minus_runner_up")
    if b:
        rows.append([f"{b['best']} - {b['runner_up']}, validation (selection)", diff_cell(b["f1"])])
    rows.append(
        [
            f"{r['selection']['selected']} - P1, held-out (once)",
            diff_cell(r["heldout"]["selected_minus_P1"]["f1"]),
        ]
    )
    return table(["Comparison", "Δ overall F1 [95% CI]"], rows)


def heldout_table(r: dict) -> str:
    sel = r["selection"]["selected"]
    rows = []
    for s in ("P1", sel):
        v = r["heldout"][s]
        rows.append(
            [
                name(r, s),
                f"{f3(v['overall_f1'])} {ci(v['overall_f1_ci95'])}",
                f3(v["answerable_f1"]),
                pct(v["abstention_rate_unanswerable"]),
                pct(v["false_abstention_rate"]),
            ]
        )
    header = [
        f"Held-out ({r['heldout']['P1']['n']:,} questions)",
        "overall F1 [95% CI]",
        "answerable F1",
        "abstains on unanswerable",
        "abstains on answerable",
    ]
    return table(header, rows)


def tables(r: dict) -> list[str]:
    return [gates_table(r), validation_table(r), paired_table(r), heldout_table(r)]


def readme_tables(r: dict) -> list[str]:
    sel = r["selection"]["selected"]
    rows = []
    for s in ("P1", sel):
        v, lat = r["heldout"][s], r["latency"][s]
        rows.append(
            [
                name(r, s),
                f"{f3(v['overall_f1'])} {ci(v['overall_f1_ci95'])}",
                gib(r, s),
                f"{lat['p50_s']:.2f}",
            ]
        )
    header = [
        f"Held-out ({r['heldout']['P1']['n']:,}, incl. unanswerable)",
        "overall F1 [95% CI]",
        "GPU memory GiB",
        "p50 s (T4)",
    ]
    d = r["heldout"]["selected_minus_P1"]["f1"]
    verdict = "a tie: the 95% CI contains 0" if contains_zero(d["ci95"]) else "CI excludes 0"
    return [table(header, rows) + f"\n\n{sel} - P1 on held-out: {diff_cell(d)} ({verdict})."]


def main() -> int:
    r = json.loads(RESULTS.read_text(encoding="utf-8"))
    print("\n\n".join(tables(r)))
    print("\n<!-- README -->\n")
    print("\n\n".join(readme_tables(r)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
