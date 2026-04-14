"""Ollama reverse proxy under /api/*."""
from __future__ import annotations

from datetime import datetime, timezone

import httpx
from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.auth import verify_bearer_key
from app.proxy import OLLAMA_BASE_URL, filter_request_headers, filter_response_headers

router = APIRouter()

INFERENCE_PATHS = {"chat", "generate", "embeddings", "embed"}


def _is_inference(path: str) -> bool:
    first = path.split("/", 1)[0]
    return first in INFERENCE_PATHS


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@router.api_route(
    "/api/{path:path}",
    methods=["GET", "POST", "PUT", "DELETE", "HEAD", "PATCH"],
)
async def proxy(
    path: str,
    request: Request,
    authorization: str | None = Header(default=None),
):
    db = request.app.state.db
    key_row = await verify_bearer_key(db=db, authorization=authorization)
    if key_row is None:
        raise HTTPException(status_code=401, detail="invalid or missing API key")

    inference = _is_inference(path)
    if inference:
        await db.set_config_value("last_inference_at", _now_iso())
        request.app.state.active_inferences = (
            getattr(request.app.state, "active_inferences", 0) + 1
        )

    url = f"{OLLAMA_BASE_URL}/api/{path}"
    body = await request.body()
    headers = filter_request_headers(request.headers)

    client = httpx.AsyncClient(timeout=None)
    try:
        req = client.build_request(
            request.method, url,
            params=request.query_params,
            headers=headers, content=body,
        )
        upstream = await client.send(req, stream=True)
    except Exception:
        await client.aclose()
        raise

    async def body_iter():
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            await upstream.aclose()
            await client.aclose()
            if inference:
                await db.set_config_value("last_inference_at", _now_iso())
                request.app.state.active_inferences = max(
                    request.app.state.active_inferences - 1, 0
                )

    return StreamingResponse(
        body_iter(),
        status_code=upstream.status_code,
        headers=filter_response_headers(upstream.headers),
        media_type=upstream.headers.get("content-type"),
    )
