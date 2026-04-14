"""Tests for FastAPI app factory and core routing."""
import pytest


@pytest.mark.anyio
async def test_root_redirects_to_setup_without_user(client):
    resp = await client.get("/", follow_redirects=False)
    assert resp.status_code in (302, 307)
    assert resp.headers["location"] == "/setup"


@pytest.mark.anyio
async def test_health_endpoint(client):
    resp = await client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
