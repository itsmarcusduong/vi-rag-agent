# ADR-0012: Streamlit demo in its own container

Status: Accepted (2026-12-16), issue #66.

## Context
The service (ADR-0010) has only an HTTP API and its Swagger page. Recruiters and reviewers need a way to
try the system and to read its measured results without opening JSON files or reports.

## Decision
- **Streamlit app** (`app/`), chosen by the author, with two pages:
  - **Ask:** calls the API's `POST /ask` and shows the answer, abstention, the three passages with the
    answer highlighted, and the timings;
  - **Results:** charts and tables read at run time from `results/*.json`. Each number carries its
    file and key path, and tests check those paths against the real files, so no number is typed by
    hand.
- **Own container** (`Dockerfile.demo`) in `docker-compose.yml` on port 8501, talking to the API over
  HTTP. The results directory is mounted read-only rather than copied into the image, so the dashboard
  always shows the committed files.
- **Testable logic** lives in `src/vi_rag_agent/demo/`; the pages are also tested with Streamlit's
  `AppTest` against a fake API.

## Consequences
- One more image (Streamlit with pandas and altair) and port; `docker compose up` still starts everything.
- The demo shows whatever model the API serves; on a 4 GB laptop answers take seconds (ADR-0011).

## Alternatives considered
- **A page served by FastAPI itself:** no extra container or dependencies, but hand-written HTML/JS.
  The author preferred Streamlit.
- **A static dashboard on GitHub Pages:** visible without running anything; possible later, from the
  same `vi_rag_agent.demo.summary` extraction.
