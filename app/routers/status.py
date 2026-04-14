"""System status endpoints: /status, /status/disk, /status/gpu."""
from __future__ import annotations

import os
import shutil
import time
from datetime import datetime, timezone

import httpx
from fastapi import APIRouter, Cookie, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from app.auth import (
    SESSION_COOKIE_NAME, verify_bearer_key, verify_session_cookie,
)
from app.gpu import read_gpu_info
from app.proxy import OLLAMA_BASE_URL

router = APIRouter()

WORKSPACE_ROOT = "/workspace"
_START_TIME = time.time()


async def _require_bearer_or_session(request, authorization, cori_session):
    db = request.app.state.db
    if await verify_bearer_key(db=db, authorization=authorization) is not None:
        return
    secret = request.app.state.session_secret
    if await verify_session_cookie(
        db=db, secret=secret, cookie=cori_session
    ) is not None:
        return
    raise HTTPException(status_code=401, detail="authentication required")


@router.get("/status")
async def status_overview(
    request: Request,
    authorization: str | None = Header(default=None),
    cori_session: str | None = Cookie(
        default=None, alias=SESSION_COOKIE_NAME
    ),
):
    await _require_bearer_or_session(request, authorization, cori_session)
    db = request.app.state.db
    settings = await request.app.state.settings.resolved(db)

    last_raw = await db.get_config_value("last_inference_at")
    now = datetime.now(timezone.utc)
    if last_raw:
        last = datetime.fromisoformat(last_raw.replace("Z", "+00:00"))
        idle = int((now - last).total_seconds())
    else:
        last = None
        idle = 0

    shutdown_after_s = settings.shutdown_after_minutes * 60
    shutdown_in = None
    if shutdown_after_s > 0 and last is not None:
        shutdown_in = max(shutdown_after_s - idle, 0)

    ollama_running = False
    try:
        async with httpx.AsyncClient(timeout=2) as c:
            r = await c.get(f"{OLLAMA_BASE_URL}/")
            ollama_running = r.status_code < 500
    except Exception:
        pass

    return {
        "ollama": "running" if ollama_running else "down",
        "last_inference_at": last_raw,
        "idle_seconds": idle,
        "shutdown_after_seconds": shutdown_after_s,
        "shutdown_in_seconds": shutdown_in,
        "uptime_seconds": int(time.time() - _START_TIME),
    }


@router.get("/status/disk")
async def status_disk(
    request: Request,
    authorization: str | None = Header(default=None),
    cori_session: str | None = Cookie(
        default=None, alias=SESSION_COOKIE_NAME
    ),
):
    await _require_bearer_or_session(request, authorization, cori_session)
    path = WORKSPACE_ROOT if os.path.exists(WORKSPACE_ROOT) else "/"
    usage = shutil.disk_usage(path)
    total_gb = round(usage.total / 1024**3, 2)
    used_gb = round(usage.used / 1024**3, 2)
    free_gb = round(usage.free / 1024**3, 2)
    pct = round((usage.used / usage.total) * 100, 2) if usage.total else 0.0
    return {
        "workspace": {
            "total_gb": total_gb, "used_gb": used_gb,
            "free_gb": free_gb, "percent_used": pct,
        }
    }


@router.get("/status/gpu")
async def status_gpu(
    request: Request,
    authorization: str | None = Header(default=None),
    cori_session: str | None = Cookie(
        default=None, alias=SESSION_COOKIE_NAME
    ),
):
    await _require_bearer_or_session(request, authorization, cori_session)
    return JSONResponse(await read_gpu_info())
