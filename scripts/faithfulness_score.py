"""Score the labelled M5.1 faithfulness sheet (docs/protocols/m51_agent.md).

    python scripts/faithfulness_score.py [local/m51_faithfulness_sheet.csv]

Reads the labelled sheet (tolerates Excel re-saving it with ';' separators or another encoding),
writes the committed labels file ``docs/annotations/m51_faithfulness_labels.csv`` (question id,
token, label: no dataset text) and ``results/m51_faithfulness.json``: supported rate per system with
a Wilson 95% CI, and agreement between the human ``supported`` label and the automatic check.
"""

from __future__ import annotations

import csv
import io
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from faithfulness_sheet import LABELS, RESULTS, SHEET, items, token  # noqa: E402

LABELS_OUT = Path("docs/annotations/m51_faithfulness_labels.csv")
OUT = Path("results/m51_faithfulness.json")


def wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(centre - half, 4), round(centre + half, 4)]


def read_labels(path: Path) -> dict[str, str]:
    """token -> label from the sheet, whatever delimiter or encoding Excel saved it with."""
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1258", "latin-1"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    header = text.splitlines()[0]
    delimiter = ";" if header.count(";") > header.count(",") else ","
    labels = {}
    for row in csv.DictReader(io.StringIO(text), delimiter=delimiter):
        labels[row["token"].strip()] = (row.get("label") or "").strip().lower()
    return labels


def score(results: dict, labels: dict[str, str]) -> tuple[dict, list[dict]]:
    pairs = items(results)
    expected = {token(q, s): (q, s) for q, s in pairs}
    missing = sorted(set(expected) - set(labels))
    unknown = sorted(set(labels) - set(expected))
    bad = sorted(t for t in expected if t in labels and labels[t] not in LABELS)
    if missing or unknown or bad:
        raise ValueError(
            f"sheet does not match the sample: missing={missing} unknown={unknown} "
            f"invalid labels={bad}"
        )
    out: dict = {"n_items": len(pairs), "labels_allowed": list(LABELS), "systems": {}}
    agree = []
    rows = []
    for t, (q, s) in sorted(expected.items(), key=lambda kv: (kv[1][1], kv[1][0])):
        label = labels[t]
        auto = results["per_question"]["heldout"][s][q]["grounded"]
        agree.append((label == "supported") == bool(auto))
        rows.append({"qid": q, "token": t, "label": label})
        stats = out["systems"].setdefault(s, {"n": 0, **{lab: 0 for lab in LABELS}})
        stats["n"] += 1
        stats[label] += 1
    for stats in out["systems"].values():
        stats["supported_rate"] = round(stats["supported"] / stats["n"], 4)
        stats["supported_ci95"] = wilson(stats["supported"], stats["n"])
    out["agreement_with_auto_grounded"] = round(sum(agree) / len(agree), 4)
    return out, rows


def main(argv: list[str]) -> int:
    sheet = Path(argv[1]) if len(argv) > 1 else SHEET
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    out, rows = score(results, read_labels(sheet))
    LABELS_OUT.parent.mkdir(parents=True, exist_ok=True)
    with LABELS_OUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["qid", "token", "label"])
        writer.writeheader()
        writer.writerows(rows)
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
