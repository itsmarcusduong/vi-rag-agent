from pathlib import Path

from vi_rag_agent.generation import (
    MAX_PASSAGE_CHARS,
    SYSTEM_CLOSED,
    SYSTEM_RAG,
    build_messages,
    clean_answer,
)


def test_rag_prompt_numbers_passages_in_rank_order_and_truncates():
    msgs = build_messages("Thủ đô?", ["A" * 2000, "B"])
    assert msgs[0] == {"role": "system", "content": SYSTEM_RAG}
    user = msgs[1]["content"]
    assert user.index("[1] ") < user.index("[2] B")
    assert "A" * MAX_PASSAGE_CHARS in user and "A" * (MAX_PASSAGE_CHARS + 1) not in user
    assert user.endswith("Câu hỏi: Thủ đô?\nTrả lời:")


def test_closed_book_prompt_has_no_passages():
    msgs = build_messages("Thủ đô?", None)
    assert msgs[0]["content"] == SYSTEM_CLOSED
    assert "Đoạn văn" not in msgs[1]["content"]


def test_system_prompts_match_the_protocol_text():
    # Copied from docs/protocols/m5_generation.md; a change here needs a new protocol.
    assert SYSTEM_RAG == (
        "Bạn là trợ lý hỏi đáp tiếng Việt. Chỉ dùng thông tin trong các đoạn văn được cung cấp. "
        "Trả lời bằng một cụm từ ngắn, trích nguyên văn từ đoạn văn nếu có thể, không giải thích."
    )


def test_clean_answer():
    assert clean_answer('\n Trả lời: "Hà Nội"\nGiải thích thêm') == "Hà Nội"
    assert clean_answer("   ") == ""
    assert clean_answer("“Sông Hồng”") == "Sông Hồng"


def _protocol_quote(path, header):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    i = next(n for n, line in enumerate(lines) if line.startswith(header)) + 1
    out = []
    while i < len(lines) and lines[i].startswith(">"):
        out.append(lines[i][1:].strip())
        i += 1
    return " ".join(out)


def test_m51_prompts_equal_the_protocol_text():
    from vi_rag_agent.generation import SYSTEM_AGENT, SYSTEM_RAG_ABSTAIN

    proto = Path(__file__).parents[1] / "docs" / "protocols" / "m51_agent.md"
    assert _protocol_quote(proto, "**P1 system prompt**") == SYSTEM_RAG_ABSTAIN
    assert _protocol_quote(proto, "**A1 system prompt:**") == SYSTEM_AGENT


def test_build_messages_with_custom_system():
    from vi_rag_agent.generation import SYSTEM_RAG_ABSTAIN, build_messages

    msgs = build_messages("Q?", ["p"], system=SYSTEM_RAG_ABSTAIN)
    assert msgs[0]["content"] == SYSTEM_RAG_ABSTAIN and "[1] p" in msgs[1]["content"]


def test_revision_from_path():
    from vi_rag_agent.generation import revision_from_path

    path = "/root/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236/config.json"
    assert revision_from_path(path) == "c202236"
    assert revision_from_path("C:\\hf\\snapshots\\abc\\config.json") == "abc"
    assert revision_from_path("/some/local/dir/config.json") is None
    assert revision_from_path(None) is None


class FakeOOM(Exception):
    pass


def test_run_with_oom_split_keeps_order_and_splits_until_it_fits():
    from vi_rag_agent.generation import run_with_oom_split

    calls, splits = [], []

    def run(items):
        calls.append(list(items))
        if len(items) > 2:  # only batches of at most 2 fit in "memory"
            raise FakeOOM
        return [x * 10 for x in items]

    out = run_with_oom_split(
        run, [1, 2, 3, 4, 5], lambda e: isinstance(e, FakeOOM), lambda: splits.append(1)
    )
    assert out == [10, 20, 30, 40, 50]
    assert calls[0] == [1, 2, 3, 4, 5] and [1, 2] in calls and [4, 5] in calls
    assert len(splits) == 2  # [1..5] -> [1,2] + [3,4,5] -> [3] + [4,5]


def test_run_with_oom_split_reraises_other_errors_and_single_item_oom():
    import pytest

    from vi_rag_agent.generation import run_with_oom_split

    def other(items):
        raise ValueError("bad input")

    with pytest.raises(ValueError):
        run_with_oom_split(other, [1, 2], lambda e: isinstance(e, FakeOOM))

    def always_oom(items):
        raise FakeOOM

    with pytest.raises(FakeOOM):
        run_with_oom_split(always_oom, [1, 2, 3], lambda e: isinstance(e, FakeOOM))
