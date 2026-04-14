import respx
from httpx import Response
from unittest.mock import AsyncMock, patch

from app.auth import generate_api_key, hash_api_key


async def _auth(db):
    key, prefix = generate_api_key()
    await db.create_api_key(
        name="t", key_hash=hash_api_key(key), key_prefix=prefix
    )
    return {"Authorization": f"Bearer {key}"}


async def test_status_requires_auth(client):
    assert (await client.get("/status")).status_code == 401
    assert (await client.get("/status/disk")).status_code == 401
    assert (await client.get("/status/gpu")).status_code == 401


async def test_status_endpoint_shape(client, db):
    headers = await _auth(db)
    with respx.mock(base_url="http://127.0.0.1:11434") as mock:
        mock.get("/").mock(
            return_value=Response(200, text="Ollama is running")
        )
        resp = await client.get("/status", headers=headers)
    assert resp.status_code == 200
    body = resp.json()
    for key in (
        "ollama", "last_inference_at", "idle_seconds",
        "shutdown_after_seconds", "shutdown_in_seconds", "uptime_seconds",
    ):
        assert key in body


async def test_status_disk_reports_workspace(client, db, tmp_path):
    headers = await _auth(db)
    with patch("app.routers.status.WORKSPACE_ROOT", str(tmp_path)):
        resp = await client.get("/status/disk", headers=headers)
    assert resp.status_code == 200
    ws = resp.json()["workspace"]
    for key in ("total_gb", "used_gb", "free_gb", "percent_used"):
        assert key in ws
        assert isinstance(ws[key], (int, float))


async def test_status_gpu_graceful_degradation(client, db):
    headers = await _auth(db)
    with patch(
        "app.gpu.asyncio.create_subprocess_exec",
        AsyncMock(side_effect=FileNotFoundError),
    ):
        resp = await client.get("/status/gpu", headers=headers)
    assert resp.status_code == 200
    assert resp.json() == {"gpu": "unavailable"}
