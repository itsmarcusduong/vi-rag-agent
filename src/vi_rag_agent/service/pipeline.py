"""P1 as a service: hybrid top-3 retrieval, the abstention prompt, one generator call (ADR-0008)."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field

from ..generation import MAX_NEW_TOKENS, SYSTEM_RAG_ABSTAIN, build_messages, clean_answer
from ..qa import is_abstention
from .generators import Generator
from .retriever import TOP_K, HybridRetriever


@dataclass
class Answer:
    question: str
    answer: str
    abstained: bool
    passage_ids: list[str]
    passages: list[str]
    tokens: int = 0
    timings: dict = field(default_factory=dict)


class RAGPipeline:
    def __init__(
        self,
        retriever: HybridRetriever,
        corpus: Mapping[str, str],
        generator: Generator,
        top_k: int = TOP_K,
        backend: str = "unknown",
        model: str = "unknown",
    ):
        self.retriever = retriever
        self.corpus = corpus
        self.generator = generator
        self.top_k = top_k
        self.backend = backend
        self.model = model

    def answer(self, question: str) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")
        t0 = time.perf_counter()
        ids = self.retriever.search(question, k=self.top_k)
        t1 = time.perf_counter()
        passages = [self.corpus[d] for d in ids]
        raw, n_tokens = self.generator.generate(
            [build_messages(question, passages, SYSTEM_RAG_ABSTAIN)], MAX_NEW_TOKENS
        )
        t2 = time.perf_counter()
        text = clean_answer(raw[0])
        return Answer(
            question=question,
            answer=text,
            abstained=is_abstention(text),
            passage_ids=ids,
            passages=passages,
            tokens=int(n_tokens[0]),
            timings={
                "retrieval_s": round(t1 - t0, 4),
                "generation_s": round(t2 - t1, 4),
                "total_s": round(t2 - t0, 4),
            },
        )
