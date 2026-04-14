"""First-run admin setup."""
from __future__ import annotations

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import RedirectResponse

from app.auth import SESSION_COOKIE_NAME, hash_password, sign_session

router = APIRouter()


@router.get("/setup")
async def get_setup(request: Request):
    db = request.app.state.db
    if await db.has_any_user():
        raise HTTPException(status_code=404)
    return request.app.state.templates.TemplateResponse(
        request, "setup.html", {"error": None}
    )


@router.post("/setup")
async def post_setup(
    request: Request,
    username: str = Form(default=""),
    password: str = Form(default=""),
):
    db = request.app.state.db
    if await db.has_any_user():
        raise HTTPException(status_code=404)
    if not username.strip() or len(password) < 8:
        return request.app.state.templates.TemplateResponse(
            request,
            "setup.html",
            {"error": "Username required and password must be at least 8 characters."},
            status_code=400,
        )
    user_id = await db.create_user(
        username=username.strip(), password_hash=hash_password(password)
    )
    token = sign_session(
        secret=request.app.state.session_secret, user_id=user_id
    )
    resp = RedirectResponse("/admin", status_code=303)
    resp.set_cookie(
        SESSION_COOKIE_NAME,
        token,
        httponly=True,
        secure=True,
        samesite="strict",
        max_age=60 * 60 * 24 * 7,
    )
    return resp
