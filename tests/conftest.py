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
