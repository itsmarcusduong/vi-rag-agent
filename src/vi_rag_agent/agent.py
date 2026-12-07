"""Search agent for M5.1 (docs/protocols/m51_agent.md), orchestrated with a LangGraph StateGraph.

The model starts from the same top-3 passages as plain RAG. On each step it writes one line:
``TRẢ LỜI: <answer>`` ends the run, ``TÌM: <query>`` retrieves up to 3 passages not shown before.
After ``MAX_SEARCHES`` searches a further search request gets "Hết lượt tìm. Trả lời ngay." and one
last call; at most ``MAX_CALLS`` LLM calls per question. Any output without a prefix is the answer.

The generator and the retriever are injected, so the graph is tested without a GPU.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TypedDict

from .generation import SYSTEM_AGENT, clean_answer, format_passages

ANSWER_PREFIX = "trả lời:"
SEARCH_PREFIX = "tìm:"
MAX_SEARCHES = 2
MAX_CALLS = 4
AGENT_MAX_NEW_TOKENS = 64
FORCE_MESSAGE = "Hết lượt tìm. Trả lời ngay."

# generate(messages, max_new_tokens) -> (raw text, generated tokens)
GenerateFn = Callable[[list[dict], int], tuple[str, int]]
# search(query, exclude_ids) -> [(doc_id, text), ...], at most 3 passages not in exclude_ids
SearchFn = Callable[[str, set[str]], list[tuple[str, str]]]


def parse_action(text: str) -> tuple[str, str, bool]:
    """(action, payload, has_prefix) from the first non-empty line of a model output.

    action is "answer" or "search". An unprefixed output, or a search with an empty query, is an
    answer whose payload is the raw text.
    """
    for line in text.strip().splitlines():
        line = unicodedata.normalize("NFC", line).strip()
        if not line:
            continue
        low = line.casefold()
        if low.startswith(ANSWER_PREFIX):
            return "answer", line[len(ANSWER_PREFIX) :].strip(), True
        if low.startswith(SEARCH_PREFIX):
            query = line[len(SEARCH_PREFIX) :].strip()
            if query:
                return "search", query, True
            return "answer", text, False
        return "answer", text, False
    return "answer", "", False


def parse_query(text: str, question: str) -> tuple[str, bool]:
    """A2 query from a model output: (query, valid_format).

    ``TÌM: q`` gives q; otherwise the first non-empty line is the query (invalid format); an empty
    query falls back to the question text.
    """
    action, payload, has_prefix = parse_action(text)
    if action == "search":
        return payload, True
    first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    if has_prefix:  # "TRẢ LỜI: ..." instead of a query
        first = payload
    return (first or question), False


class AgentState(TypedDict):
    messages: list[dict]
    shown: list[str]  # doc ids, in the order they were numbered
    texts: list[str]  # passage texts, same order (for groundedness)
    outputs: list[str]  # raw model outputs
    calls: int
    searches: int
    tokens: int
    forced: bool
    answer: str


@dataclass
class AgentResult:
    answer: str
    calls: int
    searches: int
    tokens: int
    shown: list[str]
    texts: list[str]
    outputs: list[str] = field(default_factory=list)

    @property
    def valid_format(self) -> bool:
        """True if every model output started with one of the two prefixes."""
        return all(parse_action(o)[2] for o in self.outputs)


def build_agent(generate: GenerateFn, search: SearchFn):
    """Compiled LangGraph graph: generate -> (search -> generate)* -> finish."""
    from langgraph.graph import END, START, StateGraph

    def generate_node(state: AgentState) -> dict:
        text, n = generate(state["messages"], AGENT_MAX_NEW_TOKENS)
        return {
            "messages": state["messages"] + [{"role": "assistant", "content": text}],
            "outputs": state["outputs"] + [text],
            "calls": state["calls"] + 1,
            "tokens": state["tokens"] + n,
        }

    def route(state: AgentState) -> str:
        action, _, _ = parse_action(state["outputs"][-1])
        if action == "answer" or state["calls"] >= MAX_CALLS:
            return "finish"
        if state["searches"] < MAX_SEARCHES:
            return "search"
        return "finish" if state["forced"] else "force"

    def search_node(state: AgentState) -> dict:
        _, query, _ = parse_action(state["outputs"][-1])
        found = search(query, set(state["shown"]))[:3]
        if found:
            body = format_passages([t for _, t in found], start=len(state["shown"]) + 1)
        else:
            body = "Không có đoạn văn mới."
        message = {"role": "user", "content": f'Kết quả tìm kiếm cho "{query}":\n{body}'}
        return {
            "messages": state["messages"] + [message],
            "shown": state["shown"] + [d for d, _ in found],
            "texts": state["texts"] + [t for _, t in found],
            "searches": state["searches"] + 1,
        }

    def force_node(state: AgentState) -> dict:
        message = {"role": "user", "content": FORCE_MESSAGE}
        return {"messages": state["messages"] + [message], "forced": True}

    def finish_node(state: AgentState) -> dict:
        action, payload, _ = parse_action(state["outputs"][-1])
        return {"answer": clean_answer(payload if action == "answer" else state["outputs"][-1])}

    graph = StateGraph(AgentState)
    graph.add_node("generate", generate_node)
    graph.add_node("search", search_node)
    graph.add_node("force", force_node)
    graph.add_node("finish", finish_node)
    graph.add_edge(START, "generate")
    graph.add_conditional_edges(
        "generate", route, {"finish": "finish", "search": "search", "force": "force"}
    )
    graph.add_edge("search", "generate")
    graph.add_edge("force", "generate")
    graph.add_edge("finish", END)
    return graph.compile()


def initial_state(question: str, passages: Sequence[tuple[str, str]]) -> AgentState:
    context = format_passages([t for _, t in passages])
    user = f"Đoạn văn:\n{context}\n\nCâu hỏi: {question}"
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_AGENT},
            {"role": "user", "content": user},
        ],
        "shown": [d for d, _ in passages],
        "texts": [t for _, t in passages],
        "outputs": [],
        "calls": 0,
        "searches": 0,
        "tokens": 0,
        "forced": False,
        "answer": "",
    }


def run_agent(graph, question: str, passages: Sequence[tuple[str, str]]) -> AgentResult:
    """Run the compiled graph on one question, starting from ``passages`` (doc_id, text)."""
    final = graph.invoke(initial_state(question, passages), {"recursion_limit": 25})
    return AgentResult(
        answer=final["answer"],
        calls=final["calls"],
        searches=final["searches"],
        tokens=final["tokens"],
        shown=list(final["shown"]),
        texts=list(final["texts"]),
        outputs=list(final["outputs"]),
    )
