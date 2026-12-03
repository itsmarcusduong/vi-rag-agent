import pytest

pytest.importorskip("langgraph")

from vi_rag_agent import agent as ag  # noqa: E402
from vi_rag_agent.generation import SYSTEM_AGENT  # noqa: E402

PASSAGES = [("d1", "Đoạn một."), ("d2", "Đoạn hai."), ("d3", "Đoạn ba.")]
CORPUS = {f"d{i}": f"Đoạn số {i} nói về chủ đề {i}." for i in range(1, 12)}


class Script:
    """Fake generator that returns scripted outputs and records what it was shown."""

    def __init__(self, outputs):
        self.outputs, self.seen, self.max_tokens = list(outputs), [], []

    def __call__(self, messages, max_new_tokens):
        self.seen.append([dict(m) for m in messages])
        self.max_tokens.append(max_new_tokens)
        return self.outputs.pop(0), 5


class Search:
    """Fake retriever: returns corpus passages in id order, skipping excluded ids."""

    def __init__(self):
        self.calls = []

    def __call__(self, query, exclude):
        self.calls.append((query, set(exclude)))
        return [(d, t) for d, t in CORPUS.items() if d not in exclude][:3]


def run(outputs):
    gen, search = Script(outputs), Search()
    result = ag.run_agent(ag.build_agent(gen, search), "Câu hỏi?", PASSAGES)
    return result, gen, search


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("TRẢ LỜI: Hà Nội", ("answer", "Hà Nội", True)),
        ("  trả lời:  Hà Nội \n thêm", ("answer", "Hà Nội", True)),
        ("TÌM: thủ đô Việt Nam", ("search", "thủ đô Việt Nam", True)),
        ("TÌM:   ", ("answer", "TÌM:   ", False)),
        ("Hà Nội", ("answer", "Hà Nội", False)),
        ("", ("answer", "", False)),
    ],
)
def test_parse_action(text, expected):
    assert ag.parse_action(text) == expected


def test_parse_action_handles_decomposed_unicode():
    import unicodedata

    decomposed = unicodedata.normalize("NFD", "TRẢ LỜI: Huế")
    action, payload, ok = ag.parse_action(decomposed)
    assert action == "answer" and ok and unicodedata.normalize("NFC", payload) == "Huế"


def test_direct_answer_is_one_call_without_search():
    result, gen, search = run(["TRẢ LỜI: Hà Nội"])
    assert (result.answer, result.calls, result.searches, result.tokens) == ("Hà Nội", 1, 0, 5)
    assert search.calls == [] and result.shown == ["d1", "d2", "d3"] and result.valid_format
    first = gen.seen[0]
    assert first[0] == {"role": "system", "content": SYSTEM_AGENT}
    assert "[1] Đoạn một." in first[1]["content"] and "[3] Đoạn ba." in first[1]["content"]
    assert gen.max_tokens == [ag.AGENT_MAX_NEW_TOKENS]


def test_search_adds_new_passages_numbered_after_shown():
    result, gen, search = run(["TÌM: chủ đề 4", "TRẢ LỜI: chủ đề 4"])
    assert search.calls == [("chủ đề 4", {"d1", "d2", "d3"})]
    assert result.shown == ["d1", "d2", "d3", "d4", "d5", "d6"]
    assert len(result.texts) == 6 and result.texts[3] == CORPUS["d4"]
    msg = gen.seen[1][-1]
    assert msg["role"] == "user" and msg["content"].startswith('Kết quả tìm kiếm cho "chủ đề 4":')
    assert "[4] Đoạn số 4" in msg["content"] and "[6] Đoạn số 6" in msg["content"]
    assert gen.seen[1][-2] == {"role": "assistant", "content": "TÌM: chủ đề 4"}
    assert (result.answer, result.calls, result.searches) == ("chủ đề 4", 2, 1)


def test_third_search_is_refused_and_forced_answer_is_taken():
    outputs = ["TÌM: a", "TÌM: b", "TÌM: c", "TRẢ LỜI: không có câu trả lời"]
    result, gen, search = run(outputs)
    assert len(search.calls) == ag.MAX_SEARCHES == 2
    assert gen.seen[3][-1] == {"role": "user", "content": ag.FORCE_MESSAGE}
    assert (result.calls, result.searches) == (4, 2)
    assert result.answer == "không có câu trả lời"


def test_calls_never_exceed_the_limit_and_last_output_is_the_answer():
    result, gen, _ = run(["TÌM: a", "TÌM: b", "TÌM: c", "TÌM: d", "TRẢ LỜI: never used"])
    assert result.calls == ag.MAX_CALLS == 4
    assert result.answer == "TÌM: d"  # protocol: an output without TRẢ LỜI is taken as the answer
    assert len(gen.outputs) == 1  # the fifth scripted output was never requested


def test_unprefixed_output_is_the_answer_and_marks_invalid_format():
    result, _, _ = run(["Hà Nội\nvì đó là thủ đô"])
    assert result.answer == "Hà Nội" and result.calls == 1 and not result.valid_format


def test_search_with_no_new_passages():
    gen, calls = Script(["TÌM: x", "TRẢ LỜI: y"]), []

    def empty(query, exclude):
        calls.append(query)
        return []

    result = ag.run_agent(ag.build_agent(gen, empty), "Q?", PASSAGES)
    assert gen.seen[1][-1]["content"].endswith("Không có đoạn văn mới.")
    assert result.shown == ["d1", "d2", "d3"] and result.searches == 1


def test_search_results_are_capped_at_three():
    gen = Script(["TÌM: x", "TRẢ LỜI: y"])

    def many(query, exclude):
        return [(f"n{i}", f"t{i}") for i in range(10)]

    result = ag.run_agent(ag.build_agent(gen, many), "Q?", PASSAGES)
    assert result.shown == ["d1", "d2", "d3", "n0", "n1", "n2"]
