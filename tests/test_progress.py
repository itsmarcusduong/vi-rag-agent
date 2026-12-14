import re

from vi_rag_agent import progress as pg


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def collect():
    lines = []
    return lines, lambda msg, flush=True: lines.append(msg)


def test_fmt_duration():
    assert pg.fmt_duration(5) == "5s"
    assert pg.fmt_duration(65) == "1m05s"
    assert pg.fmt_duration(3725) == "1h02m"
    assert pg.fmt_duration(-3) == "0s"


def test_log_has_timestamp_and_elapsed():
    lines, out = collect()
    pg.log("hello", out=out)
    assert re.match(r"^\[\d\d:\d\d:\d\d \+\S+\] hello$", lines[0])


def test_progress_is_throttled_and_reports_eta():
    clock, (lines, out) = Clock(), collect()
    p = pg.Progress(100, "gen", every_s=60, clock=clock, out=out)
    assert "gen: start, 100 items" in lines[0]
    clock.t = 10
    p.update(10)  # within 60 s: silent
    assert len(lines) == 1
    clock.t = 70
    p.update(10)  # 20 done in 70 s -> 80 left at 3.5 s each = 280 s
    assert "gen: 20/100 (20%)" in lines[-1] and "ETA 4m40s" in lines[-1]
    clock.t = 80
    p.update(80)  # finishing always prints
    assert "100/100 (100%)" in lines[-1] and "done in 1m20s" in lines[-1]
    assert len(lines) == 3


def test_progress_with_zero_total():
    clock, (lines, out) = Clock(), collect()
    p = pg.Progress(0, "empty", clock=clock, out=out)
    p.update(0)
    assert "0/0 (100%)" in lines[-1]
