import asyncio
import re

import respx
from httpx import Response

from app.auth import SESSION_COOKIE_NAME, hash_password, sign_session


async def _login(client, db):
    uid = await db.create_user(
        username="admin", password_hash=hash_password("x" * 10)
    )
    client.cookies.set(
        SESSION_COOKIE_NAME,
        sign_session(
            secret=client._transport.app.state.session_secret, user_id=uid
        ),
    )


async def _csrf(client, path="/admin/models"):
    text = (await client.get(path)).text
    m = re.search(r'name="csrf_token"[^>]*value="([^"]+)"', text)
    assert m
    return m.group(1)


async def test_models_page_lists_models(client, db):
    await _login(client, db)
    with respx.mock(base_url="http://127.0.0.1:11434") as mock:
        mock.get("/api/tags").mock(
            return_value=Response(200, json={
                "models": [{
                    "name": "llama3:latest",
                    "size": 4700000000,
                    "modified_at": "2026-04-01T00:00:00Z",
                }],
            })
        )
        mock.get("/api/ps").mock(
            return_value=Response(200, json={"models": []})
        )
        resp = await client.get("/admin/models")
    assert resp.status_code == 200
    assert "llama3:latest" in resp.text


async def test_pull_creates_job_and_progress_reported(client, db):
    await _login(client, db)
    csrf = await _csrf(client)
    async def stream_body():
        yield b'{"status":"pulling manifest"}\n'
        yield b'{"status":"pulling 1234","completed":50,"total":100}\n'
        yield b'{"status":"success"}\n'
    with respx.mock(base_url="http://127.0.0.1:11434") as mock:
        mock.post("/api/pull").mock(
            return_value=Response(
                200,
                headers={"content-type": "application/x-ndjson"},
                stream=stream_body(),
            )
        )
        resp = await client.post(
            "/admin/models/pull",
            data={"name": "llama3", "csrf_token": csrf},
        )
        assert resp.status_code == 200
        job_id = resp.json()["job_id"]
        for _ in range(40):
            r = await client.get(f"/admin/models/pull/{job_id}")
            if r.json()["status"] == "success":
                break
            await asyncio.sleep(0.05)
        body = r.json()
    assert body["status"] == "success"


async def test_delete_model(client, db):
    await _login(client, db)
    csrf = await _csrf(client)
    with respx.mock(base_url="http://127.0.0.1:11434") as mock:
        route = mock.delete("/api/delete").mock(
            return_value=Response(200, json={})
        )
        resp = await client.post(
            "/admin/models/llama3/delete",
            data={"csrf_token": csrf},
            follow_redirects=False,
        )
    assert route.called
    assert resp.status_code in (302, 303, 307)
