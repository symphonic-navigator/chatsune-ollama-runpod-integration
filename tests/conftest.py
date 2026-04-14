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


from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient


@pytest.fixture
async def client(db, tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", db.path)
    from app.main import create_app
    app = create_app(db=db)
    transport = ASGITransport(app=app)
    async with LifespanManager(app):
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            c._transport = transport  # expose for session-secret access in tests
            yield c
