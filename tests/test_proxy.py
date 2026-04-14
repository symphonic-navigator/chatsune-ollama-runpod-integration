from datetime import datetime, timedelta, timezone

import respx
from httpx import Response

from app.auth import generate_api_key, hash_api_key


async def _make_key(db):
    key, prefix = generate_api_key()
    await db.create_api_key(
        name="t", key_hash=hash_api_key(key), key_prefix=prefix
    )
    return key


async def test_api_requires_bearer(client):
    resp = await client.get("/api/tags")
    assert resp.status_code == 401


async def test_api_forwards_simple_get(client, db):
    key = await _make_key(db)
    with respx.mock(base_url="http://127.0.0.1:11434") as mock:
        route = mock.get("/api/tags").mock(
            return_value=Response(200, json={"models": []})
        )
        resp = await client.get(
            "/api/tags", headers={"Authorization": f"Bearer {key}"}
        )
    assert route.called
    assert resp.status_code == 200
    assert resp.json() == {"models": []}


async def test_api_forwards_post_with_body(client, db):
    key = await _make_key(db)
    with respx.mock(base_url="http://127.0.0.1:11434") as mock:
        mock.post("/api/show").mock(
            return_value=Response(200, json={"ok": True})
        )
        resp = await client.post(
            "/api/show",
            headers={"Authorization": f"Bearer {key}"},
            json={"name": "llama3"},
        )
    assert resp.status_code == 200
    assert resp.json() == {"ok": True}


async def test_api_wrong_key_rejected(client):
    resp = await client.get(
        "/api/tags", headers={"Authorization": "Bearer cori_bogus"}
    )
    assert resp.status_code == 401


async def test_streaming_chat_passes_chunks_through(client, db):
    key = await _make_key(db)
    chunks = [b'{"done":false,"content":"hi"}\n', b'{"done":true}\n']

    async def stream_body():
        for c in chunks:
            yield c

    with respx.mock(base_url="http://127.0.0.1:11434") as mock:
        mock.post("/api/chat").mock(
            return_value=Response(
                200,
                headers={"content-type": "application/x-ndjson"},
                stream=stream_body(),
            )
        )
        async with client.stream(
            "POST", "/api/chat",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": "llama3", "messages": []},
        ) as resp:
            collected = b""
            async for part in resp.aiter_bytes():
                collected += part
            assert resp.status_code == 200
    assert b'"content":"hi"' in collected
    assert b'"done":true' in collected


async def test_inference_updates_last_inference_at(client, db):
    key = await _make_key(db)
    assert await db.get_config_value("last_inference_at") is None
    with respx.mock(base_url="http://127.0.0.1:11434") as mock:
        mock.post("/api/generate").mock(
            return_value=Response(200, json={"response": "ok", "done": True})
        )
        await client.post(
            "/api/generate",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": "llama3", "prompt": "hi"},
        )
    stamp = await db.get_config_value("last_inference_at")
    assert stamp is not None
    when = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    assert datetime.now(timezone.utc) - when < timedelta(seconds=5)


async def test_non_inference_path_does_not_update_timestamp(client, db):
    key = await _make_key(db)
    with respx.mock(base_url="http://127.0.0.1:11434") as mock:
        mock.get("/api/tags").mock(return_value=Response(200, json={}))
        await client.get(
            "/api/tags", headers={"Authorization": f"Bearer {key}"}
        )
    assert await db.get_config_value("last_inference_at") is None
