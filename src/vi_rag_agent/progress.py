"""Timestamped progress logs for long runs (Kaggle kernels print nothing else for hours, #55).

``log("message")`` prints ``[HH:MM:SS +1h02m] message`` and flushes. ``Progress`` prints
``label: done/total (pct) rate, elapsed, ETA`` when it starts, at most once every ``every_s``
seconds while running, and when it finishes.
"""

from __future__ import annotations

import time
from collections.abc import Callable

_START = time.perf_counter()


def fmt_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def log(message: str, clock: Callable[[], float] = time.perf_counter, out=print) -> None:
    """Print one timestamped line with the time since the process started."""
    stamp = time.strftime("%H:%M:%S")
    out(f"[{stamp} +{fmt_duration(clock() - _START)}] {message}", flush=True)


class Progress:
    """Throttled progress for a loop of ``total`` items."""

    def __init__(
        self,
        total: int,
        label: str,
        every_s: float = 60.0,
        clock: Callable[[], float] = time.perf_counter,
        out=print,
    ) -> None:
        self.total, self.label, self.every_s = total, label, every_s
        self.clock, self.out = clock, out
        self.done = 0
        self.started = self.last = clock()
        log(f"{label}: start, {total} items", clock, out)

    def line(self) -> str:
        elapsed = self.clock() - self.started
        pct = 100.0 * self.done / self.total if self.total else 100.0
        rate = self.done / elapsed if elapsed > 0 else 0.0
        if self.done >= self.total:
            tail = f"done in {fmt_duration(elapsed)}"
        elif self.done:
            tail = f"ETA {fmt_duration(elapsed / self.done * (self.total - self.done))}"
        else:
            tail = "ETA unknown"
        return (
            f"{self.label}: {self.done}/{self.total} ({pct:.0f}%), {rate:.2f}/s, "
            f"elapsed {fmt_duration(elapsed)}, {tail}"
        )

    def update(self, n: int = 1) -> None:
        self.done += n
        now = self.clock()
        if self.done >= self.total or now - self.last >= self.every_s:
            self.last = now
            log(self.line(), self.clock, self.out)
