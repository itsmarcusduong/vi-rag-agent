import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fs = _load("faithfulness_sheet")
fsc = _load("faithfulness_score")

RESULTS = {
    "faithfulness_sample": {"P1": ["train:1", "train:2"], "A1": ["train:2", "train:3"]},
    "per_question": {
        "heldout": {
            "P1": {
                "train:1": {"pred": "Hà Nội", "shown": ["d1"], "grounded": True},
                "train:2": {"pred": "Huế", "shown": ["d2"], "grounded": False},
            },
            "A1": {
                "train:2": {"pred": "Huế", "shown": ["d2", "d1"], "grounded": True},
                "train:3": {"pred": "Đà Nẵng", "shown": ["d3"], "grounded": True},
            },
        }
    },
}
QUESTIONS = {"train:1": "Q1?", "train:2": "Q2?", "train:3": "Q3?"}
CORPUS = {"d1": "Thủ đô là Hà Nội.", "d2": "x" * 2000, "d3": "Đà Nẵng."}


def test_sheet_is_blind_complete_and_truncated():
    rows = fs.rows(RESULTS, QUESTIONS, CORPUS)
    assert len(rows) == 4 and [r["item"] for r in rows] == [1, 2, 3, 4]
    assert all("P1" not in str(r) and "A1" not in str(r) for r in rows)
    assert len({r["token"] for r in rows}) == 4  # same qid in both systems -> different tokens
    long = next(r for r in rows if r["passages"].startswith("[1] xxx"))
    assert len(long["passages"].split("\n\n")[0]) == len("[1] ") + fs.MAX_PASSAGE_CHARS
    assert fs.items(RESULTS) == fs.items(RESULTS)  # fixed shuffle


def test_token_is_deterministic_and_system_specific():
    assert fs.token("train:2", "P1") == fs.token("train:2", "P1")
    assert fs.token("train:2", "P1") != fs.token("train:2", "A1")


def write_labelled(tmp_path, labels, delimiter=",", encoding="utf-8-sig"):
    rows = fs.rows(RESULTS, QUESTIONS, CORPUS)
    path = tmp_path / "sheet.csv"
    lines = [delimiter.join(["item", "token", "answer", "label"])]
    for r, label in zip(rows, labels, strict=True):
        lines.append(delimiter.join([str(r["item"]), r["token"], r["answer"], label]))
    path.write_bytes("\n".join(lines).encode(encoding, errors="replace"))
    return path, rows


@pytest.mark.parametrize(("delimiter", "encoding"), [(",", "utf-8-sig"), (";", "cp1258")])
def test_read_labels_survives_excel_resave(tmp_path, delimiter, encoding):
    path, rows = write_labelled(
        tmp_path, ["supported", "Partial ", "unsupported", "supported"], delimiter, encoding
    )
    labels = fsc.read_labels(path)
    assert labels[rows[1]["token"]] == "partial" and len(labels) == 4


def test_score_counts_rates_and_agreement(tmp_path):
    rows = fs.rows(RESULTS, QUESTIONS, CORPUS)
    by_pair = dict(zip(fs.items(RESULTS), rows, strict=True))
    wanted = {
        ("train:1", "P1"): "supported",
        ("train:2", "P1"): "supported",
        ("train:2", "A1"): "partial",
        ("train:3", "A1"): "supported",
    }
    labels = {by_pair[p]["token"]: lab for p, lab in wanted.items()}
    out, committed = fsc.score(RESULTS, labels)
    assert out["systems"]["P1"]["supported_rate"] == 1.0
    assert out["systems"]["A1"]["supported"] == 1 and out["systems"]["A1"]["partial"] == 1
    # agreement: P1 train:1 yes/True ok; P1 train:2 yes/False no; A1 train:2 partial/True no;
    # A1 train:3 yes/True ok -> 2/4
    assert out["agreement_with_auto_grounded"] == 0.5
    assert {"qid", "token", "label"} == set(committed[0]) and len(committed) == 4


def test_score_rejects_incomplete_or_invalid_sheets():
    pairs = fs.items(RESULTS)
    tokens = [fs.token(q, s) for q, s in pairs]
    with pytest.raises(ValueError, match="missing"):
        fsc.score(RESULTS, {t: "supported" for t in tokens[:3]})
    with pytest.raises(ValueError, match="invalid"):
        fsc.score(RESULTS, {t: "yes" for t in tokens})
    with pytest.raises(ValueError, match="unknown"):
        fsc.score(RESULTS, {**{t: "supported" for t in tokens}, "zzz": "supported"})


def test_wilson_against_hand_value():
    # 40/50: p = 0.8, z = 1.96 -> [0.6696, 0.8876] (computed by hand from the Wilson formula)
    assert fsc.wilson(40, 50) == [0.6696, 0.8876]
    assert fsc.wilson(0, 0) == [0.0, 0.0]
