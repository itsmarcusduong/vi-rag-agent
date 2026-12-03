"""Render the M5 report tables from results/m5_generation.json (no number is typed by hand).

Usage: ``python scripts/report_m5.py [results/m5_generation.json]`` prints Markdown tables.
``tests/test_reports.py`` checks that every table printed here appears verbatim in
``docs/reports/v0.5.0.md`` (report tables) and ``README.md`` (README tables).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RESULTS = Path("results/m5_generation.json")
NAMES = {"L1": "Qwen3.5-4B", "L2": "Gemma 4 E4B-it", "L3": "Qwen3.5-9B"}
B_LABELS = {
    "B0_hybrid_top3": "B0 hybrid top-3 (reference)",
    "B1_hybrid_top1": "B1 hybrid top-1",
    "B2_hybrid_top5": "B2 hybrid top-5",
    "B3_bm25_top3": "B3 BM25 top-3",
    "B4_oracle": "B4 oracle passage",
}


def f3(x: float) -> str:
    return f"{x:.3f}"


def signed(x: float) -> str:
    return f"{x:+.3f}"


def ci(pair: list[float], sign: bool = False) -> str:
    fmt = signed if sign else f3
    return f"[{fmt(pair[0])}, {fmt(pair[1])}]"


def diff_cell(d: dict) -> str:
    return f"{signed(d['mean_diff'])} {ci(d['ci95'], sign=True)}"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def stage_a_table(r: dict) -> str:
    rows = []
    for lid in ("L1", "L2", "L3"):
        if lid not in r.get("models", {}):
            rows.append(
                [f"{lid} {NAMES[lid]}", "failed: " + r["failures"].get(lid, "?")] + [""] * 6
            )
            continue
        cb, hy = r["stage_a"][f"{lid}/closed_book"], r["stage_a"][f"{lid}/hybrid_top3"]
        rows.append(
            [
                f"{lid} {NAMES[lid]}",
                f"{f3(cb['f1'])} {ci(cb['f1_ci95'])}",
                f"{f3(hy['em'])} {ci(hy['em_ci95'])}",
                f"{f3(hy['f1'])} {ci(hy['f1_ci95'])}",
                diff_cell(hy["paired_vs_closed_book"]["f1"]),
                f"{hy['mean_generated_tokens']:.1f}",
                f"{hy['questions_per_second']:.2f}",
                f"{hy['peak_gpu_gb']:.1f}",
            ]
        )
    header = [
        "Model (4-bit NF4)",
        "closed-book F1 [95% CI]",
        "hybrid top-3 EM [95% CI]",
        "hybrid top-3 F1 [95% CI]",
        "ΔF1 vs closed-book [95% CI]",
        "tokens / answer",
        "questions / s",
        "peak GPU GB",
    ]
    return table(header, rows)


def stage_b_table(r: dict) -> str:
    rows = []
    for key, label in B_LABELS.items():
        v = r["stage_b"][key]
        d = v.get("paired_vs_B0", {}).get("f1")
        rows.append(
            [
                label,
                f3(v["em"]),
                f"{f3(v['f1'])} {ci(v['f1_ci95'])}",
                diff_cell(d) if d else "reference",
                f"{d['better']} / {d['worse']}" if d else "-",
            ]
        )
    header = ["Context (Qwen3.5-9B)", "EM", "F1 [95% CI]", "ΔF1 vs B0 [95% CI]", "better / worse"]
    return table(header, rows)


def heldout_table(r: dict) -> str:
    k = r["selected_k"]["k"]
    labels = {
        "closed_book": "closed-book",
        f"bm25_top{k}": f"BM25 top-{k}",
        f"hybrid_top{k}": f"hybrid top-{k} (ADR-0003)",
    }
    rows = []
    for key, label in labels.items():
        v = r["heldout"][key]
        rows.append(
            [
                label,
                f"{f3(v['em'])} {ci(v['em_ci95'])}",
                f"{f3(v['f1'])} {ci(v['f1_ci95'])}",
                f"{v['questions_per_second']:.2f}",
            ]
        )
    header = ["System (Qwen3.5-9B)", "EM [95% CI]", "F1 [95% CI]", "questions / s"]
    return table(header, rows)


def paired_table(r: dict) -> str:
    p = r["heldout"]["paired"]
    rows = []
    for key, label in (
        ("hybrid_vs_closed_book", "hybrid vs closed-book"),
        ("hybrid_vs_bm25", "hybrid vs BM25"),
    ):
        em, f1 = p[key]["em"], p[key]["f1"]
        rows.append([label, diff_cell(em), diff_cell(f1), f"{f1['better']} / {f1['worse']}"])
    header = ["Held-out comparison", "ΔEM [95% CI]", "ΔF1 [95% CI]", "F1 better / worse"]
    return table(header, rows)


def readme_tables(r: dict) -> list[str]:
    """The two compact tables shown in README.md."""
    sel = r["selected_model"]["id"]
    order = [sel] + sorted(
        (lid for lid in r["models"] if lid != sel),
        key=lambda lid: -r["stage_a"][f"{lid}/hybrid_top3"]["f1"],
    )
    rows = []
    for lid in order:
        hy, cb = r["stage_a"][f"{lid}/hybrid_top3"], r["stage_a"][f"{lid}/closed_book"]
        name = NAMES[lid] + (" (selected)" if lid == sel else "")
        rows.append([name, f3(hy["em"]), f"{f3(hy['f1'])} {ci(hy['f1_ci95'])}", f3(cb["f1"])])
    val = table(["Validation (1,000), hybrid top-3", "EM", "F1 [95% CI]", "closed-book F1"], rows)

    k = r["selected_k"]["k"]
    p = r["heldout"]["paired"]
    rows = []
    for key, label, diff in (
        (f"hybrid_top{k}", f"hybrid top-{k} (selected)", None),
        (f"bm25_top{k}", f"BM25 top-{k}", p["hybrid_vs_bm25"]["f1"]),
        ("closed_book", "closed-book", p["hybrid_vs_closed_book"]["f1"]),
    ):
        v = r["heldout"][key]
        cell = "reference"
        if diff:  # shown from the other system's side: negate the hybrid-minus-other difference
            low, high = -diff["ci95"][1], -diff["ci95"][0]
            cell = f"{signed(-diff['mean_diff'])} {ci([low, high], sign=True)}"
        rows.append([label, f3(v["em"]), f"{f3(v['f1'])} {ci(v['f1_ci95'])}", cell])
    model = NAMES[sel]
    held = table(
        [f"Held-out (2,000), {model}", "EM", "F1 [95% CI]", f"ΔF1 vs hybrid top-{k} [95% CI]"], rows
    )
    return [val, held]


def tables(r: dict) -> list[str]:
    return [stage_a_table(r), stage_b_table(r), heldout_table(r), paired_table(r)]


def main(argv: list[str]) -> int:
    path = Path(argv[1]) if len(argv) > 1 else RESULTS
    r = json.loads(path.read_text(encoding="utf-8"))
    print("\n\n".join(tables(r)))
    print("\n<!-- README -->\n")
    print("\n\n".join(readme_tables(r)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
