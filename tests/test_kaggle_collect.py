import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "kaggle_collect", Path(__file__).parents[1] / "scripts" / "kaggle_collect.py"
)
kc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kc)

GOOD = "a" * 40


def ancestor(commit):
    return commit == GOOD


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_copies_output_found_anywhere_under_kout(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write(tmp_path / "kout" / "results" / "m5.json", {"git_commit": GOOD, "x": 1})
    assert kc.collect(Path("kout"), ["results/m5.json"], ancestor) == []
    assert json.loads(Path("results/m5.json").read_text())["x"] == 1


def test_rejects_foreign_commit_missing_commit_and_bad_json(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write(tmp_path / "kout" / "a.json", {"git_commit": "b" * 40})
    write(tmp_path / "kout" / "b.json", {"no": "commit"})
    (tmp_path / "kout" / "c.json").write_text("{not json", encoding="utf-8")
    errors = kc.collect(
        Path("kout"), ["results/a.json", "results/b.json", "results/c.json"], ancestor
    )
    assert len(errors) == 3
    assert "not part of this branch" in errors[0]
    assert "no git_commit" in errors[1]
    assert "not valid JSON" in errors[2]
    assert not Path("results").exists()  # nothing copied


def test_all_or_nothing_when_one_output_is_missing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write(tmp_path / "kout" / "a.json", {"git_commit": GOOD})
    errors = kc.collect(Path("kout"), ["results/a.json", "results/missing.json"], ancestor)
    assert errors == ["missing output results/missing.json"]
    assert not Path("results/a.json").exists()


def test_is_ancestor_uses_git(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.chdir(tmp_path)
    run = lambda *a: subprocess.run(a, check=True, capture_output=True)  # noqa: E731
    run("git", "init", "-q")
    run(
        "git",
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "a",
    )
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    assert kc.is_ancestor(head)
    assert not kc.is_ancestor("0" * 40)


def test_collect_workflow_runs_tools_from_main():
    # kaggle/<job> branches may predate the tool scripts (run 46917644468); only the job registry
    # is read from the branch itself.
    workflow = (Path(__file__).parents[1] / ".github/workflows/kaggle-collect.yml").read_text(
        "utf-8"
    )
    import re

    used = set(re.findall(r"python (\S*scripts/\w+\.py)", workflow))
    branch_scripts = {u for u in used if not u.startswith(".tools/")}
    assert branch_scripts == {"scripts/kaggle_job.py"}
    assert {".tools/scripts/kaggle_collect.py", ".tools/scripts/kaggle_log_tail.py"} <= used
    assert "path: .tools" in workflow
