"""Build the serving pipeline from environment variables (ADR-0010).

| Variable | Default | Meaning |
|---|---|---|
| ``VRA_GENERATOR`` | ``ollama`` | ``ollama``, ``hf`` (P1, GPU of about 12 GB) or ``fake`` |
| ``OLLAMA_URL`` | ``http://localhost:11434`` | Ollama server |
| ``OLLAMA_MODEL`` | ``DEFAULT_OLLAMA_MODEL`` | Ollama model tag |
| ``HF_MODEL`` | ``Qwen/Qwen3.5-9B`` | model for the ``hf`` backend |
| ``VRA_CACHE_DIR`` | ``.cache/vi-rag-agent`` | passage-embedding cache |
| ``VRA_SMOKE`` | unset | ``1``: tiny built-in corpus, hashing encoder, no download (CI) |

The corpus is downloaded from the Hugging Face mirror at start-up; nothing is stored in the image.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

import numpy as np

from ..dense import ENCODERS, prepare
from ..progress import log
from .generators import FakeGenerator, OllamaGenerator
from .pipeline import RAGPipeline
from .retriever import HybridRetriever, cached_embeddings

# Provisional until the M6 run selects a model under docs/protocols/m6_serving.md.
DEFAULT_OLLAMA_MODEL = "qwen3.5:2b-q4_K_M"
DEFAULT_HF_MODEL = "Qwen/Qwen3.5-9B"
ENCODER = "multilingual-e5-base"


@dataclass(frozen=True)
class Settings:
    generator: str = "ollama"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = DEFAULT_OLLAMA_MODEL
    hf_model: str = DEFAULT_HF_MODEL
    cache_dir: str = ".cache/vi-rag-agent"
    smoke: bool = False

    @classmethod
    def from_env(cls, env: dict | None = None) -> Settings:
        env = os.environ if env is None else env
        s = cls(
            generator=env.get("VRA_GENERATOR", cls.generator).strip().lower(),
            ollama_url=env.get("OLLAMA_URL", cls.ollama_url),
            ollama_model=env.get("OLLAMA_MODEL", cls.ollama_model),
            hf_model=env.get("HF_MODEL", cls.hf_model),
            cache_dir=env.get("VRA_CACHE_DIR", cls.cache_dir),
            smoke=env.get("VRA_SMOKE", "").strip() == "1",
        )
        if s.generator not in ("ollama", "hf", "fake"):
            raise ValueError(f"VRA_GENERATOR must be ollama, hf or fake, not {s.generator!r}")
        return s

    @property
    def model(self) -> str:
        return {"ollama": self.ollama_model, "hf": self.hf_model, "fake": "fake"}[self.generator]


def make_generator(settings: Settings):
    if settings.generator == "fake":
        return FakeGenerator()
    if settings.generator == "ollama":
        return OllamaGenerator(settings.ollama_model, settings.ollama_url)
    from ..generation import HFGenerator  # pragma: no cover - needs a GPU

    return HFGenerator(settings.hf_model, batch_size=1)  # pragma: no cover


def load_encoder():  # pragma: no cover - downloads the e5 model
    """e5 query and passage encoders (sentence-transformers, CPU or GPU)."""
    from sentence_transformers import SentenceTransformer

    spec = ENCODERS[ENCODER]
    model = SentenceTransformer(spec.model_name)
    model.max_seq_length = spec.max_seq_length

    def encode(texts: list[str], kind: str):
        return model.encode(
            prepare(texts, spec, kind, None),
            batch_size=64,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

    return spec, encode


def build_pipeline(  # pragma: no cover - downloads data and models
    settings: Settings, corpus: dict | None = None
) -> RAGPipeline:
    """Download the corpus (unless given), embed it (cached) and connect the generator."""
    if corpus is None:
        from ..data import load_viquad

        log("loading UIT-ViQuAD 2.0 passages")
        corpus = load_viquad().corpus
    doc_ids = list(corpus)
    texts = [corpus[d] for d in doc_ids]
    spec, encode = load_encoder()
    emb, hit = cached_embeddings(
        settings.cache_dir, doc_ids, spec.model_name, lambda: encode(texts, "passage")
    )
    log(f"{len(doc_ids)} passages, embeddings {'from cache' if hit else 'computed'}")
    retriever = HybridRetriever(doc_ids, texts, emb, lambda qs: encode(qs, "query"))
    return RAGPipeline(
        retriever,
        corpus,
        make_generator(settings),
        backend=settings.generator,
        model=settings.model,
    )


# ---------------- smoke mode (CI only: checks the image wiring, not quality) ----------------
SMOKE_CORPUS = {
    "s1": "Hà Nội là thủ đô của Việt Nam.",
    "s2": "Thành phố Hồ Chí Minh là thành phố đông dân nhất Việt Nam.",
    "s3": "Sông Hồng chảy qua Hà Nội.",
    "s4": "Phở là món ăn nổi tiếng của Việt Nam.",
}


def hash_encode(texts: list[str], dim: int = 256) -> np.ndarray:
    """Character-trigram hashing embeddings; deterministic and dependency-free."""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    out[:, 0] = 1.0  # never a zero vector
    for row, text in enumerate(texts):
        t = f"  {text.lower()}  "
        for i in range(len(t) - 2):
            h = int(hashlib.md5(t[i : i + 3].encode("utf-8")).hexdigest(), 16)
            out[row, 1 + h % (dim - 1)] += 1.0
    return out


def build_smoke_pipeline(settings: Settings) -> RAGPipeline:
    doc_ids = list(SMOKE_CORPUS)
    texts = [SMOKE_CORPUS[d] for d in doc_ids]
    retriever = HybridRetriever(doc_ids, texts, hash_encode(texts), hash_encode)
    return RAGPipeline(
        retriever,
        SMOKE_CORPUS,
        make_generator(settings),
        backend=settings.generator,
        model=settings.model,
    )
