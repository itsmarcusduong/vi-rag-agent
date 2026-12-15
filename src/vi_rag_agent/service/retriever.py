"""ADR-0003 hybrid retrieval for one query at a time, with an on-disk embedding cache.

The search logic is the one used by the M5.1/M5.2 scripts: BM25 and e5 each return their top 100,
fused with reciprocal rank fusion (k = 10). The M6 retrieval gate checks that this class reproduces
validation MRR@10 = 0.8054 (docs/protocols/m6_serving.md).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from ..bm25 import BM25Params, BM25Retriever
from ..dense import DenseRetriever
from ..fusion import reciprocal_rank_fusion

DEPTH, RRF_K, TOP_K = 100, 10, 3
EncodeFn = Callable[[list[str]], np.ndarray]


class HybridRetriever:
    """BM25 + dense search fused with RRF; ``encode_query`` maps query strings to embeddings."""

    def __init__(
        self,
        doc_ids: Sequence[str],
        texts: Sequence[str],
        passage_embeddings: np.ndarray,
        encode_query: EncodeFn,
        dense_backend: str = "numpy",
    ):
        if len(doc_ids) != len(texts):
            raise ValueError("one text per document id is required")
        self.doc_ids = list(doc_ids)
        self.bm25 = BM25Retriever(self.doc_ids, list(texts), BM25Params(1.5, 0.75))
        self.dense = DenseRetriever(self.doc_ids, passage_embeddings, backend=dense_backend)
        self.encode_query = encode_query

    def search(self, query: str, k: int = TOP_K) -> list[str]:
        """Ids of the top ``k`` passages for ``query``, best first."""
        if k <= 0:
            raise ValueError("k must be positive")
        lexical = [d for d, _ in self.bm25.search(query, k=DEPTH)]
        semantic = [
            d for d, _ in self.dense.search_embeddings(self.encode_query([query]), k=DEPTH)[0]
        ]
        fused = reciprocal_rank_fusion([lexical, semantic], k=RRF_K, top_n=DEPTH)
        return [d for d, _ in fused][:k]


def corpus_fingerprint(doc_ids: Sequence[str], model_name: str) -> str:
    """Stable key for an embedding cache: the encoder name and the ordered passage ids."""
    h = hashlib.sha256(model_name.encode("utf-8"))
    for d in doc_ids:
        h.update(b"\0" + d.encode("utf-8"))
    return h.hexdigest()[:16]


def cached_embeddings(
    cache_dir: str | Path,
    doc_ids: Sequence[str],
    model_name: str,
    compute: Callable[[], np.ndarray],
) -> tuple[np.ndarray, bool]:
    """Load passage embeddings from ``cache_dir`` or compute and save them.

    Returns ``(embeddings, from_cache)``. A cache whose ids do not match is ignored and rewritten.
    """
    cache_dir = Path(cache_dir)
    key = corpus_fingerprint(doc_ids, model_name)
    emb_path = cache_dir / f"passages-{key}.npy"
    meta_path = cache_dir / f"passages-{key}.json"
    if emb_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        emb = np.load(emb_path)
        if meta.get("doc_ids") == list(doc_ids) and len(emb) == len(doc_ids):
            return emb, True
    emb = np.asarray(compute(), dtype=np.float32)
    if len(emb) != len(doc_ids):
        raise ValueError("compute() must return one embedding per passage")
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(emb_path, emb)
    meta_path.write_text(
        json.dumps({"model": model_name, "doc_ids": list(doc_ids)}, ensure_ascii=False),
        encoding="utf-8",
    )
    return emb, False
