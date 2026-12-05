"""Build the blind faithfulness sheet for M5.1 (docs/protocols/m51_agent.md).

Run on the author's machine (it downloads UIT-ViQuAD to rebuild questions and passages, which are
never committed):

    pip install -e ".[data,retrieval]"
    python scripts/faithfulness_sheet.py

Writes ``local/m51_faithfulness_sheet.csv`` (git-ignored, UTF-8 with BOM so Excel shows Vietnamese).
Rows from both systems are shuffled; each row has only an opaque token, never the system name.
Fill the ``label`` column with ``supported``, ``partial`` or ``unsupported`` and save.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

RESULTS = Path("results/m51_agent.json")
SHEET = Path("local/m51_faithfulness_sheet.csv")
SHUFFLE_SEED = 54
MAX_PASSAGE_CHARS = 1200
LABELS = ("supported", "partial", "unsupported")
COLUMNS = ["item", "token", "question", "passages", "answer", "label"]


def token(qid: str, system: str) -> str:
    """Opaque, reproducible id for one (question, system) pair; the system cannot be read off it."""
    return hashlib.sha256(f"m51|{system}|{qid}".encode()).hexdigest()[:10]


def items(results: dict) -> list[tuple[str, str]]:
    """(qid, system) pairs of the faithfulness sample, shuffled with a fixed seed."""
    pairs = [(q, s) for s, qids in results["faithfulness_sample"].items() for q in qids]
    order = np.random.default_rng(SHUFFLE_SEED).permutation(len(pairs))
    return [pairs[i] for i in order]


def rows(results: dict, questions: dict, corpus: dict) -> list[dict]:
    out = []
    for n, (qid, system) in enumerate(items(results), start=1):
        rec = results["per_question"]["heldout"][system][qid]
        passages = "\n\n".join(
            f"[{i}] {corpus[d][:MAX_PASSAGE_CHARS]}" for i, d in enumerate(rec["shown"], start=1)
        )
        out.append(
            {
                "item": n,
                "token": token(qid, system),
                "question": questions[qid],
                "passages": passages,
                "answer": rec["pred"],
                "label": "",
            }
        )
    return out


def write_sheet(path: Path, sheet_rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(sheet_rows)


def main(argv: list[str]) -> int:  # pragma: no cover - needs the dataset download
    from vi_rag_agent.data import load_viquad

    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    bench = load_viquad()
    questions = {**bench.queries["validation"], **bench.queries["train"]}
    sheet_rows = rows(results, questions, bench.corpus)
    write_sheet(SHEET, sheet_rows)
    print(
        f"wrote {len(sheet_rows)} rows to {SHEET}; fill the label column with: {', '.join(LABELS)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
