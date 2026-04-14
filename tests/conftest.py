"""Shared pytest fixtures — populated in later tasks."""
from pathlib import Path

import pytest

from app.database import Database


@pytest.fixture
async def db(tmp_path: Path):
    """A fresh Database with schema applied, using a temp SQLite file."""
    path = tmp_path / "test.db"
    database = Database(str(path))
    await database.connect()
    try:
        yield database
    finally:
        await database.close()


from httpx import ASGITransport, AsyncClient


@pytest.fixture
async def client(db, tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", db.path)
    from app.main import create_app
    app = create_app(db=db)
    # Manually trigger ASGI lifespan so app.state is populated before requests.
    lifespan_queue: list = []
    started = False

    async def receive():
        if not lifespan_queue:
            import asyncio
            await asyncio.sleep(0)  # yield once so startup runs first
        return lifespan_queue.pop(0)

    async def send(message):
        pass

    import asyncio

    # Run startup
    lifespan_queue.append({"type": "lifespan.startup"})
    startup_task = asyncio.ensure_future(
        app({"type": "lifespan", "asgi": {"version": "3.0"}}, receive, send)
    )
    # Give the lifespan coroutine time to reach its yield
    await asyncio.sleep(0.05)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        c._transport = transport  # expose for session-secret access in tests
        yield c

    # Shutdown
    lifespan_queue.append({"type": "lifespan.shutdown"})
    try:
        await asyncio.wait_for(startup_task, timeout=2)
    except (asyncio.TimeoutError, Exception):
        pass
