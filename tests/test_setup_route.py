"""Tests for the /setup first-run flow."""
from __future__ import annotations

import pytest


@pytest.mark.anyio
async def test_get_setup_shows_form(client):
    resp = await client.get("/setup")
    assert resp.status_code == 200
    assert "<form" in resp.text
    assert "username" in resp.text
    assert "password" in resp.text


@pytest.mark.anyio
async def test_post_setup_creates_user_and_sets_cookie(client):
    resp = await client.post(
        "/setup",
        data={"username": "admin", "password": "hunter22!"},
        follow_redirects=False,
    )
    assert resp.status_code in (302, 303, 307)
    assert resp.headers["location"] == "/admin"
    cookies = resp.headers.get_list("set-cookie")
    assert any("cori_session=" in c for c in cookies)
    assert any("HttpOnly" in c for c in cookies)
    assert any("Secure" in c for c in cookies)
    assert any("samesite=strict" in c.lower() for c in cookies)


@pytest.mark.anyio
async def test_post_setup_rejects_empty(client):
    resp = await client.post(
        "/setup", data={"username": "", "password": ""}
    )
    assert resp.status_code == 400


@pytest.mark.anyio
async def test_setup_disabled_after_first_run(client, db):
    from app.auth import hash_password
    await db.create_user(
        username="admin", password_hash=hash_password("x" * 10)
    )
    assert (await client.get("/setup")).status_code == 404
    r = await client.post(
        "/setup", data={"username": "a", "password": "b"}
    )
    assert r.status_code == 404
