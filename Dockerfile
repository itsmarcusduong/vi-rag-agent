# API + hybrid retriever on the CPU (ADR-0010). The generator runs elsewhere: an Ollama container
# (docker-compose.yml) or, for P1, a GPU machine with the `hf` backend outside Docker.
# No data, index or model weights are baked in: they are downloaded at first start into /cache.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/cache/hf \
    VRA_CACHE_DIR=/cache/vi-rag-agent

WORKDIR /app

# CPU-only PyTorch first, so sentence-transformers does not pull the CUDA build (several GB).
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.11.0"

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[retrieval,dense,data,api]" "sentence-transformers==5.7.0"

RUN useradd --create-home --uid 1000 app && mkdir -p /cache && chown app:app /cache
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=900s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"

CMD ["uvicorn", "vi_rag_agent.service.api:app", "--host", "0.0.0.0", "--port", "8000"]
