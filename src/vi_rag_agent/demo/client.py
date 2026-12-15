"""Small HTTP client for the service API (``GET /health``, ``POST /ask``)."""

from __future__ import annotations

import requests


class ApiError(RuntimeError):
    pass


def _url(base: str, path: str) -> str:
    return base.rstrip("/") + path


def health(base: str, timeout: float = 5.0) -> dict:
    try:
        r = requests.get(_url(base, "/health"), timeout=timeout)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        raise ApiError(f"API not reachable at {base}: {e}") from e


def ask(base: str, question: str, timeout: float = 300.0) -> dict:
    try:
        r = requests.post(_url(base, "/ask"), json={"question": question}, timeout=timeout)
    except requests.RequestException as e:
        raise ApiError(f"API not reachable at {base}: {e}") from e
    if r.status_code != 200:
        try:
            detail = r.json().get("detail")
        except ValueError:
            detail = r.text[:200]
        raise ApiError(f"API returned HTTP {r.status_code}: {detail}")
    return r.json()
