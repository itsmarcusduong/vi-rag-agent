"""Copy a Kaggle kernel's declared outputs into the repository, after a provenance check.

Used by the `kaggle` workflow (after its own wait) and by `kaggle-collect` (scheduled), which also
picks up kernels that were started by hand with "Save & Run All" in the Kaggle editor.

An output is accepted only if it is valid JSON whose ``git_commit`` is an ancestor of (or equal to)
the checked-out HEAD, so a result produced from other code is never committed to this branch.

Usage: ``python scripts/kaggle_collect.py <kout_dir> <output> [<output> ...]``.
Exit code 0 if every output was copied, 1 otherwise (nothing is copied unless all pass).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path


def is_ancestor(commit: str) -> bool:
    """True if ``commit`` is reachable from HEAD in the current repository."""
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, "HEAD"], capture_output=True
    )
    return result.returncode == 0


def find_output(kout: Path, output: str) -> Path | None:
    matches = sorted(p for p in kout.rglob(Path(output).name) if p.is_file())
    return matches[0] if matches else None


def check(path: Path, ancestor=is_ancestor) -> str | None:
    """Return an error message, or None if the file may be committed."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return f"{path}: not valid JSON ({exc})"
    commit = data.get("git_commit") if isinstance(data, dict) else None
    if not commit or not isinstance(commit, str):
        return f"{path}: no git_commit recorded"
    if not ancestor(commit):
        return f"{path}: git_commit {commit[:7]} is not part of this branch"
    return None


def collect(kout: Path, outputs: list[str], ancestor=is_ancestor) -> list[str]:
    """Copy all outputs if all pass; return the list of errors (empty on success)."""
    found, errors = {}, []
    for output in outputs:
        path = find_output(kout, output)
        if path is None:
            errors.append(f"missing output {output}")
            continue
        error = check(path, ancestor)
        if error:
            errors.append(error)
        else:
            found[output] = path
    if errors:
        return errors
    for output, path in found.items():
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, output)
        print(f"copied {path} -> {output}")
    return []


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    errors = collect(Path(argv[1]), argv[2:])
    for error in errors:
        print(f"::error::{error}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
