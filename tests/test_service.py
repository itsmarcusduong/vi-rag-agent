"""Service (M6, ADR-0010) on synthetic data: retriever, cache, generators, pipeline and HTTP API."""

import io
import json
import urllib.error

import numpy as np
import pytest

from vi_rag_agent.fusion import reciprocal_rank_fusion
from vi_rag_agent.generation import ABSTAIN_ANSWER, SYSTEM_RAG_ABSTAIN
from vi_rag_agent.service.build import DEFAULT_OLLAMA_MODEL, Settings
from vi_rag_agent.service.generators import (
    FakeGenerator,
    OllamaError,
    OllamaGenerator,
    strip_think,
)
from vi_rag_agent.service.pipeline import RAGPipeline
from vi_rag_agent.service.retriever import (
    HybridRetriever,
    cached_embeddings,
    corpus_fingerprint,
)

CORPUS = {
    "p1": "Hà Nội là thủ đô của Việt Nam.",
    "p2": "Thành phố Hồ Chí Minh là thành phố lớn nhất Việt Nam.",
    "p3": "Sông Hồng chảy qua Hà Nội.",
    "p4": "Phở là món ăn nổi tiếng của Việt Nam.",
    "p5": "Đà Nẵng nằm ở miền Trung.",
}
VOCAB = sorted({w.lower().strip(".") for t in CORPUS.values() for w in t.split()})


def bag(texts):
    """Bag-of-words embeddings over the toy vocabulary (plus a constant so no vector is zero)."""
    rows = []
    for t in texts:
        words = [w.lower().strip(".?") for w in t.split()]
        rows.append([1.0] + [float(words.count(v)) for v in VOCAB])
    return np.array(rows, dtype=np.float32)


def make_retriever():
    ids = list(CORPUS)
    texts = [CORPUS[d] for d in ids]
    return HybridRetriever(ids, texts, bag(texts), bag)


# ---------------- retriever ----------------
def test_search_is_rrf_of_bm25_and_dense():
    r = make_retriever()
    q = "thủ đô Hà Nội"
    lexical = [d for d, _ in r.bm25.search(q, k=100)]
    semantic = [d for d, _ in r.dense.search_embeddings(bag([q]), k=100)[0]]
    expected = [d for d, _ in reciprocal_rank_fusion([lexical, semantic], k=10, top_n=100)][:3]
    assert r.search(q) == expected
    assert r.search(q)[0] == "p1"
    assert len(r.search(q, k=2)) == 2


def test_search_uses_rrf_k_10(monkeypatch):
    """x is ranked (1, 8), y (4, 4): RRF k = 10 puts x first, k = 60 would put y first."""
    r = make_retriever()
    lexical = ["x", "f1", "f2", "y", "f3", "f4", "f5", "f6"]
    semantic = ["g1", "g2", "g3", "y", "g4", "g5", "g6", "x"]
    monkeypatch.setattr(r.bm25, "search", lambda q, k: [(d, 1.0) for d in lexical])
    monkeypatch.setattr(r.dense, "search_embeddings", lambda e, k: [[(d, 1.0) for d in semantic]])
    assert r.search("q")[0] == "x"


def test_search_rejects_bad_k():
    with pytest.raises(ValueError):
        make_retriever().search("Hà Nội", k=0)


def test_retriever_requires_one_text_per_id():
    with pytest.raises(ValueError):
        HybridRetriever(["a", "b"], ["x"], np.ones((2, 2)), bag)


def test_cache_computes_once_and_reloads(tmp_path):
    ids = list(CORPUS)
    calls = []

    def compute():
        calls.append(1)
        return bag([CORPUS[d] for d in ids])

    emb1, hit1 = cached_embeddings(tmp_path, ids, "m", compute)
    emb2, hit2 = cached_embeddings(tmp_path, ids, "m", compute)
    assert (hit1, hit2) == (False, True)
    assert len(calls) == 1
    np.testing.assert_array_equal(emb1, emb2)


def test_cache_misses_when_ids_or_model_change(tmp_path):
    ids = list(CORPUS)
    cached_embeddings(tmp_path, ids, "m", lambda: bag(list(CORPUS.values())))
    _, hit_model = cached_embeddings(tmp_path, ids, "other", lambda: bag(list(CORPUS.values())))
    _, hit_order = cached_embeddings(
        tmp_path, ids[::-1], "m", lambda: bag(list(CORPUS.values())[::-1])
    )
    assert not hit_model and not hit_order
    assert corpus_fingerprint(ids, "m") != corpus_fingerprint(ids[::-1], "m")


def test_cache_recomputes_when_stored_ids_differ(tmp_path):
    ids = list(CORPUS)
    cached_embeddings(tmp_path, ids, "m", lambda: bag(list(CORPUS.values())))
    meta = next(tmp_path.glob("*.json"))
    meta.write_text(json.dumps({"model": "m", "doc_ids": ids[::-1]}), encoding="utf-8")
    _, hit = cached_embeddings(tmp_path, ids, "m", lambda: bag(list(CORPUS.values())))
    assert not hit


def test_cache_rejects_wrong_length(tmp_path):
    with pytest.raises(ValueError):
        cached_embeddings(tmp_path, ["a", "b"], "m", lambda: np.ones((1, 3)))


# ---------------- generators ----------------
@pytest.mark.parametrize(
    "raw,expected,leaked",
    [
        ("Hà Nội", "Hà Nội", False),
        ("<think>\nlý do\n</think>\n\nHà Nội", "Hà Nội", True),
        ("Hà Nội <think>chưa xong", "Hà Nội", True),
        ("<think>a</think>x<think>b</think>y", "xy", True),
    ],
)
def test_strip_think(raw, expected, leaked):
    assert strip_think(raw) == (expected, leaked)


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def fake_ollama(routes, seen):
    def opener(req, timeout):
        body = json.loads(req.data.decode("utf-8")) if req.data else None
        seen.append((req.full_url, body))
        result = routes[req.full_url.split("11434", 1)[1]]
        if isinstance(result, Exception):
            raise result
        return FakeResponse(json.dumps(result).encode("utf-8"))

    return opener


def test_ollama_payload_follows_protocol_and_parses_answer():
    seen = []
    routes = {"/api/chat": {"message": {"content": "<think></think>Hà Nội"}, "eval_count": 4}}
    gen = OllamaGenerator("m:tag", "http://x:11434", opener=fake_ollama(routes, seen))
    texts, counts = gen.generate([[{"role": "user", "content": "q1"}]] * 2, max_new_tokens=48)
    assert texts == ["Hà Nội", "Hà Nội"] and counts == [4, 4]
    assert gen.think_leaks == 2
    body = seen[0][1]
    assert body["model"] == "m:tag" and body["stream"] is False and body["think"] is False
    assert body["options"] == {"temperature": 0, "seed": 0, "num_ctx": 4096, "num_predict": 48}
    assert len(seen) == 2  # one request per question


def test_ollama_reads_digest_memory_and_version():
    routes = {
        "/api/tags": {"models": [{"name": "other"}, {"name": "m:tag", "digest": "abc"}]},
        "/api/ps": {"models": [{"model": "m:tag", "size_vram": 123}]},
        "/api/version": {"version": "0.40.21"},
    }
    gen = OllamaGenerator("m:tag", "http://x:11434", opener=fake_ollama(routes, []))
    assert (gen.digest(), gen.size_vram(), gen.version()) == ("abc", 123, "0.40.21")
    missing = OllamaGenerator("absent", "http://x:11434", opener=fake_ollama(routes, []))
    assert missing.digest() is None and missing.size_vram() is None


def test_ollama_errors_are_wrapped():
    err = urllib.error.HTTPError("u", 404, "nf", {}, io.BytesIO(b"model not found"))
    gen = OllamaGenerator("m", "http://x:11434", opener=fake_ollama({"/api/chat": err}, []))
    with pytest.raises(OllamaError, match="404"):
        gen.generate([[{"role": "user", "content": "q"}]])
    down = urllib.error.URLError("refused")
    gen = OllamaGenerator("m", "http://x:11434", opener=fake_ollama({"/api/chat": down}, []))
    with pytest.raises(OllamaError, match="cannot reach"):
        gen.generate([[{"role": "user", "content": "q"}]])


# ---------------- pipeline ----------------
def test_pipeline_uses_p1_prompt_and_top3():
    seen = []

    def answer(messages):
        seen.append(messages)
        return "Trả lời: Hà Nội\nthêm dòng"

    p = RAGPipeline(make_retriever(), CORPUS, FakeGenerator(answer), backend="fake", model="f")
    a = p.answer("  thủ đô Hà Nội  ")
    assert a.answer == "Hà Nội" and not a.abstained
    assert a.question == "thủ đô Hà Nội"
    assert len(a.passage_ids) == 3 and a.passages[0] == CORPUS[a.passage_ids[0]]
    assert seen[0][0] == {"role": "system", "content": SYSTEM_RAG_ABSTAIN}
    assert "[3]" in seen[0][1]["content"] and "[4]" not in seen[0][1]["content"]
    assert set(a.timings) == {"retrieval_s", "generation_s", "total_s"}


def test_pipeline_flags_abstention_and_rejects_blank():
    p = RAGPipeline(make_retriever(), CORPUS, FakeGenerator(lambda m: ABSTAIN_ANSWER.upper()))
    assert p.answer("Hà Nội").abstained
    with pytest.raises(ValueError):
        p.answer("   ")


# ---------------- settings ----------------
def test_settings_from_env():
    s = Settings.from_env({})
    assert (s.generator, s.model) == ("ollama", DEFAULT_OLLAMA_MODEL)
    s = Settings.from_env({"VRA_GENERATOR": " HF ", "HF_MODEL": "x/y"})
    assert (s.generator, s.model) == ("hf", "x/y")
    with pytest.raises(ValueError):
        Settings.from_env({"VRA_GENERATOR": "openai"})
    assert Settings.from_env({"VRA_SMOKE": "1"}).smoke and not Settings.from_env({}).smoke


def test_smoke_pipeline_answers_offline():
    from vi_rag_agent.service.build import build_smoke_pipeline, hash_encode

    a = build_smoke_pipeline(Settings(generator="fake")).answer("thủ đô Hà Nội")
    assert a.passage_ids[0] == "s1" and a.answer
    np.testing.assert_array_equal(hash_encode(["abc"]), hash_encode(["abc"]))


def test_app_builds_smoke_pipeline_at_startup():
    from fastapi.testclient import TestClient

    from vi_rag_agent.service.api import create_app

    app = create_app(settings=Settings(generator="fake", smoke=True))
    with TestClient(app) as c:
        assert c.get("/health").json()["passages"] == 4
        assert c.post("/ask", json={"question": "Phở"}).status_code == 200


# ---------------- HTTP API ----------------
@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from vi_rag_agent.service.api import create_app

    p = RAGPipeline(make_retriever(), CORPUS, FakeGenerator(), backend="fake", model="fake")
    with TestClient(create_app(p)) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["backend"] == "fake" and body["passages"] == 5


def test_ask(client):
    r = client.post("/ask", json={"question": "thủ đô Hà Nội"})
    assert r.status_code == 200
    body = r.json()
    assert [p["rank"] for p in body["passages"]] == [1, 2, 3]
    assert body["passages"][0]["id"] == "p1"
    assert body["answer"] == "Hà Nội là"  # FakeGenerator: first three words of passage [1]
    assert body["abstained"] is False


BAD = [{}, {"question": ""}, {"question": "   "}, {"question": "x" * 501}]


@pytest.mark.parametrize("payload", BAD)
def test_ask_rejects_bad_input(client, payload):
    assert client.post("/ask", json=payload).status_code == 422


def test_ask_returns_503_when_ollama_is_down():
    from fastapi.testclient import TestClient

    from vi_rag_agent.service.api import create_app

    def boom(messages):
        raise OllamaError("cannot reach Ollama")

    p = RAGPipeline(make_retriever(), CORPUS, FakeGenerator(boom))
    with TestClient(create_app(p)) as c:
        r = c.post("/ask", json={"question": "Hà Nội"})
    assert r.status_code == 503 and "Ollama" in r.json()["detail"]
