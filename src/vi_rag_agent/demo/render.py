"""Pure helpers for showing an answer next to the passages it came from."""

from __future__ import annotations

import html
import re

_SPLIT = re.compile(r",|;|\s+và\s+|\s+hoặc\s+", flags=re.IGNORECASE)


def answer_parts(answer: str) -> list[str]:
    """The answer itself, then its list items (for answers such as "Hà Nội, Nam Định và Huế")."""
    answer = answer.strip()
    if not answer:
        return []
    parts = [answer]
    for p in _SPLIT.split(answer):
        p = p.strip(" .")
        if len(p) >= 2 and p.lower() != answer.lower() and p not in parts:
            parts.append(p)
    return parts


def find_spans(text: str, answer: str) -> list[tuple[int, int]]:
    """Spans of ``text`` matching the answer (whole, else its parts), case-insensitive."""
    low = text.lower()
    parts = answer_parts(answer)
    if not parts:
        return []
    candidates = [parts[0]] if parts[0].lower() in low else parts[1:]
    spans: list[tuple[int, int]] = []
    for part in candidates:
        needle = part.lower()
        start = low.find(needle)
        while start != -1:
            spans.append((start, start + len(needle)))
            start = low.find(needle, start + len(needle))
    spans.sort()
    merged: list[tuple[int, int]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(e, merged[-1][1]))
        else:
            merged.append((s, e))
    return merged


def highlight_html(text: str, answer: str, abstained: bool = False) -> str:
    """``text`` escaped for HTML, answer matches in ``<mark>`` (none if abstained)."""
    if abstained:
        return html.escape(text)
    out, pos = [], 0
    for s, e in find_spans(text, answer):
        out.append(html.escape(text[pos:s]))
        out.append(f"<mark>{html.escape(text[s:e])}</mark>")
        pos = e
    out.append(html.escape(text[pos:]))
    return "".join(out)


def timing_rows(timings: dict) -> list[dict]:
    """Rows for a stacked timing bar: retrieval and generation seconds."""
    return [
        {"stage": "retrieval", "seconds": float(timings.get("retrieval_s", 0.0))},
        {"stage": "generation", "seconds": float(timings.get("generation_s", 0.0))},
    ]
