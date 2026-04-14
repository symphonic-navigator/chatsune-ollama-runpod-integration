"""Reverse proxy helpers for forwarding requests to a local Ollama."""
from __future__ import annotations

OLLAMA_BASE_URL = "http://127.0.0.1:11434"

_STRIP_REQUEST_HEADERS = {
    "host", "connection", "keep-alive", "transfer-encoding", "te",
    "trailer", "proxy-authorization", "proxy-authenticate", "upgrade",
    "authorization",
}

_STRIP_RESPONSE_HEADERS = {
    "connection", "keep-alive", "transfer-encoding", "te", "trailer",
    "upgrade", "content-length",
}


def filter_request_headers(headers) -> list[tuple[str, str]]:
    return [
        (k, v) for k, v in headers.items()
        if k.lower() not in _STRIP_REQUEST_HEADERS
    ]


def filter_response_headers(headers) -> dict[str, str]:
    return {
        k: v for k, v in headers.items()
        if k.lower() not in _STRIP_RESPONSE_HEADERS
    }
