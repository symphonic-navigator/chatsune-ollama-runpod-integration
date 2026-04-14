"""Admin UI routes (session-authenticated)."""
from __future__ import annotations

from datetime import datetime, timezone

import httpx
from fastapi import APIRouter, Cookie, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from app.auth import (
    SESSION_COOKIE_NAME,
    generate_api_key,
    hash_api_key,
    issue_csrf_token,
    verify_csrf_token,
    verify_session_cookie,
)
from app.proxy import OLLAMA_BASE_URL

router = APIRouter(prefix="/admin")


async def _require_admin(request: Request, cookie: str | None):
    db = request.app.state.db
    if not await db.has_any_user():
        raise HTTPException(status_code=307, headers={"Location": "/setup"})
    secret = request.app.state.session_secret
    user = await verify_session_cookie(db=db, secret=secret, cookie=cookie)
    if user is None:
        raise HTTPException(status_code=401, detail="login required")
    return user


async def _check_csrf(request: Request, user_id: int, token: str | None):
    if not token or not verify_csrf_token(
        secret=request.app.state.session_secret,
        user_id=user_id,
        token=token,
    ):
        raise HTTPException(status_code=400, detail="invalid csrf token")


@router.get("", response_class=HTMLResponse)
async def dashboard(
    request: Request,
    cori_session: str | None = Cookie(
        default=None, alias=SESSION_COOKIE_NAME
    ),
):
    user = await _require_admin(request, cori_session)
    db = request.app.state.db
    settings = await request.app.state.settings.resolved(db)

    last = await db.get_config_value("last_inference_at")
    shutdown_after_s = settings.shutdown_after_minutes * 60
    idle = 0
    shutdown_in = None
    if last:
        dt = datetime.fromisoformat(last.replace("Z", "+00:00"))
        idle = int((datetime.now(timezone.utc) - dt).total_seconds())
        if shutdown_after_s > 0:
            shutdown_in = max(shutdown_after_s - idle, 0)

    ollama_running = False
    try:
        async with httpx.AsyncClient(timeout=2) as c:
            r = await c.get(f"{OLLAMA_BASE_URL}/")
            ollama_running = r.status_code < 500
    except Exception:
        pass

    return request.app.state.templates.TemplateResponse(
        request,
        "admin/dashboard.html",
        {
            "user": dict(user),
            "last_inference_at": last,
            "idle_seconds": idle,
            "shutdown_after_minutes": settings.shutdown_after_minutes,
            "shutdown_in_seconds": shutdown_in,
            "ollama_running": ollama_running,
            "runpod_configured": bool(
                settings.runpod_pod_id and settings.runpod_api_key
            ),
        },
    )


@router.get("/keys", response_class=HTMLResponse)
async def keys_page(
    request: Request,
    cori_session: str | None = Cookie(
        default=None, alias=SESSION_COOKIE_NAME
    ),
):
    user = await _require_admin(request, cori_session)
    db = request.app.state.db
    csrf = issue_csrf_token(
        secret=request.app.state.session_secret, user_id=user["id"]
    )
    return request.app.state.templates.TemplateResponse(
        request,
        "admin/keys.html",
        {
            "keys": [dict(r) for r in await db.list_api_keys()],
            "csrf_token": csrf,
            "fresh_key": None,
        },
    )


@router.post("/keys", response_class=HTMLResponse)
async def keys_create(
    request: Request,
    name: str = Form(""),
    csrf_token: str = Form(""),
    cori_session: str | None = Cookie(
        default=None, alias=SESSION_COOKIE_NAME
    ),
):
    user = await _require_admin(request, cori_session)
    await _check_csrf(request, user["id"], csrf_token)
    db = request.app.state.db
    key, prefix = generate_api_key()
    await db.create_api_key(
        name=name.strip() or "unnamed",
        key_hash=hash_api_key(key),
        key_prefix=prefix,
    )
    csrf = issue_csrf_token(
        secret=request.app.state.session_secret, user_id=user["id"]
    )
    return request.app.state.templates.TemplateResponse(
        request,
        "admin/keys.html",
        {
            "keys": [dict(r) for r in await db.list_api_keys()],
            "csrf_token": csrf,
            "fresh_key": key,
        },
    )


@router.post("/keys/{key_id}/delete")
async def keys_delete(
    key_id: int,
    request: Request,
    csrf_token: str = Form(""),
    cori_session: str | None = Cookie(
        default=None, alias=SESSION_COOKIE_NAME
    ),
):
    user = await _require_admin(request, cori_session)
    await _check_csrf(request, user["id"], csrf_token)
    await request.app.state.db.delete_api_key(key_id)
    return RedirectResponse("/admin/keys", status_code=303)
