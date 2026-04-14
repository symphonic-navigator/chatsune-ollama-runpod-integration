"""SQLite persistence layer using aiosqlite directly — no ORM."""
from __future__ import annotations

import os
from datetime import datetime, timezone

import aiosqlite


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    is_admin INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS api_keys (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    key_hash TEXT NOT NULL,
    key_prefix TEXT NOT NULL,
    created_at TEXT NOT NULL,
    last_used_at TEXT
);

CREATE TABLE IF NOT EXISTS config (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class Database:
    """Owns the aiosqlite connection and schema bootstrap."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.conn: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        parent = os.path.dirname(self.path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self.conn = await aiosqlite.connect(self.path)
        self.conn.row_factory = aiosqlite.Row
        # WAL allows concurrent reads while writes are in progress — important
        # because watchdog, proxy, and admin all share one connection.
        await self.conn.execute("PRAGMA journal_mode=WAL")
        await self.conn.execute("PRAGMA synchronous=NORMAL")
        # Avoid spurious SQLITE_BUSY under contention from concurrent coroutines.
        await self.conn.execute("PRAGMA busy_timeout=5000")
        await self.conn.execute("PRAGMA foreign_keys=ON")
        await self.conn.executescript(SCHEMA)
        await self.conn.commit()

    async def close(self) -> None:
        if self.conn is not None:
            await self.conn.close()
            self.conn = None

    # ------------------------------------------------------------------
    # Users
    # ------------------------------------------------------------------

    async def has_any_user(self) -> bool:
        cursor = await self.conn.execute("SELECT 1 FROM users LIMIT 1")
        return (await cursor.fetchone()) is not None

    async def create_user(self, *, username: str, password_hash: str) -> int:
        cursor = await self.conn.execute(
            "INSERT INTO users (username, password_hash, is_admin, created_at) "
            "VALUES (?, ?, 1, ?)",
            (username, password_hash, _now_iso()),
        )
        await self.conn.commit()
        return cursor.lastrowid

    async def get_user_by_username(self, username: str) -> aiosqlite.Row | None:
        cursor = await self.conn.execute(
            "SELECT * FROM users WHERE username = ?", (username,)
        )
        return await cursor.fetchone()

    async def get_user_by_id(self, user_id: int) -> aiosqlite.Row | None:
        cursor = await self.conn.execute(
            "SELECT * FROM users WHERE id = ?", (user_id,)
        )
        return await cursor.fetchone()

    # ------------------------------------------------------------------
    # API keys
    # ------------------------------------------------------------------

    async def create_api_key(
        self, *, name: str, key_hash: str, key_prefix: str
    ) -> int:
        cursor = await self.conn.execute(
            "INSERT INTO api_keys (name, key_hash, key_prefix, created_at) "
            "VALUES (?, ?, ?, ?)",
            (name, key_hash, key_prefix, _now_iso()),
        )
        await self.conn.commit()
        return cursor.lastrowid

    async def list_api_keys(self) -> list[aiosqlite.Row]:
        cursor = await self.conn.execute(
            "SELECT * FROM api_keys ORDER BY created_at DESC"
        )
        return list(await cursor.fetchall())

    async def get_api_key_by_hash(self, key_hash: str) -> aiosqlite.Row | None:
        cursor = await self.conn.execute(
            "SELECT * FROM api_keys WHERE key_hash = ?", (key_hash,)
        )
        return await cursor.fetchone()

    async def touch_api_key_last_used(self, key_id: int) -> None:
        await self.conn.execute(
            "UPDATE api_keys SET last_used_at = ? WHERE id = ?",
            (_now_iso(), key_id),
        )
        await self.conn.commit()

    async def delete_api_key(self, key_id: int) -> None:
        await self.conn.execute(
            "DELETE FROM api_keys WHERE id = ?", (key_id,)
        )
        await self.conn.commit()

    # ------------------------------------------------------------------
    # Config key-value store
    # ------------------------------------------------------------------

    async def get_config_value(self, key: str) -> str | None:
        cursor = await self.conn.execute(
            "SELECT value FROM config WHERE key = ?", (key,)
        )
        row = await cursor.fetchone()
        return row["value"] if row else None

    async def set_config_value(self, key: str, value: str) -> None:
        await self.conn.execute(
            "INSERT INTO config (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
        await self.conn.commit()

    async def delete_config_value(self, key: str) -> None:
        await self.conn.execute("DELETE FROM config WHERE key = ?", (key,))
        await self.conn.commit()

    async def get_all_config(self) -> dict[str, str]:
        cursor = await self.conn.execute("SELECT key, value FROM config")
        return {row["key"]: row["value"] for row in await cursor.fetchall()}
