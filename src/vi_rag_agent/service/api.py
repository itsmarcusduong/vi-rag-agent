"""HTTP API: ``GET /health`` and ``POST /ask`` (ADR-0010).

Run with ``uvicorn vi_rag_agent.service.api:app``. The pipeline is built at start-up from
environment variables (see ``build.py``); tests pass a ready pipeline to ``create_app``.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .. import __version__
from .generators import OllamaError
from .pipeline import RAGPipeline

MAX_QUESTION_CHARS = 500


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


class PassageOut(BaseModel):
    rank: int
    id: str
    text: str


class AskResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    passages: list[PassageOut]
    backend: str
    model: str
    timings: dict


def create_app(pipeline: RAGPipeline | None = None, settings=None) -> FastAPI:
    state: dict = {"pipeline": pipeline}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["pipeline"] is None:
            from .build import Settings, build_pipeline, build_smoke_pipeline

            s = settings or Settings.from_env()
            if s.smoke:
                state["pipeline"] = build_smoke_pipeline(s)
            else:  # pragma: no cover - downloads data and models
                state["pipeline"] = build_pipeline(s)
        yield

    app = FastAPI(title="vi-rag-agent", version=__version__, lifespan=lifespan)

    def get() -> RAGPipeline:
        if state["pipeline"] is None:
            raise HTTPException(503, "pipeline is not ready")
        return state["pipeline"]

    @app.get("/health")
    def health() -> dict:
        p = get()
        return {
            "status": "ok",
            "version": __version__,
            "backend": p.backend,
            "model": p.model,
            "passages": len(p.corpus),
        }

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest) -> AskResponse:
        p = get()
        if not req.question.strip():
            raise HTTPException(422, "question must not be blank")
        try:
            a = p.answer(req.question)
        except OllamaError as e:
            raise HTTPException(503, str(e)) from e
        return AskResponse(
            question=a.question,
            answer=a.answer,
            abstained=a.abstained,
            passages=[
                PassageOut(rank=i, id=d, text=t)
                for i, (d, t) in enumerate(zip(a.passage_ids, a.passages, strict=True), start=1)
            ],
            backend=p.backend,
            model=p.model,
            timings=a.timings,
        )

    return app


app = create_app()
