# Chatsune Ollama RunPod Integration — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a single, self-configuring Docker image that exposes Ollama on a RunPod GPU pod behind an authenticated FastAPI gateway with an admin UI and an auto-shutdown watchdog, published as `ghcr.io/symphonic-navigator/chatsune-ollama-runpod-integration-cuda`.

**Architecture:** Two processes supervised by `s6-overlay` inside an `ollama/ollama:latest` base image: (1) Ollama bound to `127.0.0.1:11434`, (2) FastAPI + uvicorn on `0.0.0.0:8000`. FastAPI owns authentication (argon2id passwords, signed session cookies, SHA-256 API keys, HMAC CSRF tokens), proxies `/api/*` verbatim to Ollama (streaming-safe), exposes `/admin/*` (Jinja2 UI) and `/status/*` (Bearer or session), and runs a background watchdog that calls RunPod REST `POST /v1/pods/{id}/stop` after a configurable idle period. Persistent state lives on the RunPod Network Volume at `/workspace` (SQLite database, model blobs). Configuration is hybrid: environment variables provide first-run defaults, the SQLite `config` table takes precedence thereafter.

**Tech Stack:** Python 3.12, FastAPI, uvicorn, Jinja2, aiosqlite (raw, no ORM), httpx, argon2-cffi, itsdangerous, s6-overlay v3, uv (dependency management), pytest + pytest-asyncio + respx + freezegun (tests), GitHub Actions + docker/build-push-action + cosign (CI).

---

## Table of Contents

1. [Task 1 — Project scaffold](#task-1--project-scaffold)
2. [Task 2 — Database foundation](#task-2--database-foundation)
3. [Task 3 — Users & API-keys CRUD](#task-3--users--api-keys-crud)
4. [Task 4 — Config settings (env + DB precedence)](#task-4--config-settings-env--db-precedence)
5. [Task 5 — Password hashing (argon2id)](#task-5--password-hashing-argon2id)
6. [Task 6 — Session-secret bootstrap & cookie signing](#task-6--session-secret-bootstrap--cookie-signing)
7. [Task 7 — API-key generation & verification](#task-7--api-key-generation--verification)
8. [Task 8 — CSRF tokens](#task-8--csrf-tokens)
9. [Task 9 — Auth dependencies (session + bearer)](#task-9--auth-dependencies-session--bearer)
10. [Task 10 — FastAPI app skeleton + lifespan](#task-10--fastapi-app-skeleton--lifespan)
11. [Task 11 — `/setup` first-run flow](#task-11--setup-first-run-flow)
12. [Task 12 — Ollama proxy (non-streaming)](#task-12--ollama-proxy-non-streaming)
13. [Task 13 — Ollama proxy streaming + inference-timestamp update](#task-13--ollama-proxy-streaming--inference-timestamp-update)
14. [Task 14 — GPU helper with graceful degradation](#task-14--gpu-helper-with-graceful-degradation)
15. [Task 15 — `/status/*` routes](#task-15--status-routes)
16. [Task 16 — Admin templates + dashboard](#task-16--admin-templates--dashboard)
17. [Task 17 — Admin: API-key management](#task-17--admin-api-key-management)
18. [Task 18 — Admin: model management (list + delete + pull-polling)](#task-18--admin-model-management-list--delete--pull-polling)
19. [Task 19 — Admin: config page](#task-19--admin-config-page)
20. [Task 20 — RunPod REST client](#task-20--runpod-rest-client)
21. [Task 21 — Watchdog background task](#task-21--watchdog-background-task)
22. [Task 22 — s6-overlay services](#task-22--s6-overlay-services)
23. [Task 23 — Dockerfile](#task-23--dockerfile)
24. [Task 24 — GitHub Actions workflow](#task-24--github-actions-workflow)
25. [Task 25 — `.env.example` and README](#task-25--envexample-and-readme)

---

## Final File Structure

```
chatsune-ollama-runpod-integration/
├── CLAUDE.md
├── README.md
├── LICENCE                                  ← added manually by Chris
├── Dockerfile
├── .dockerignore
├── .env.example
├── .gitignore
├── pyproject.toml
├── uv.lock
├── .github/
│   └── workflows/
│       └── docker.yml
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── config.py
│   ├── database.py
│   ├── auth.py
│   ├── proxy.py
│   ├── watchdog.py
│   ├── runpod.py
│   ├── gpu.py
│   ├── routers/
│   │   ├── __init__.py
│   │   ├── setup.py
│   │   ├── admin.py
│   │   ├── status.py
│   │   └── api.py
│   ├── static/
│   │   └── app.css
│   └── templates/
│       ├── base.html
│       ├── setup.html
│       ├── admin/
│       │   ├── dashboard.html
│       │   ├── keys.html
│       │   ├── models.html
│       │   └── config.html
│       └── partials/
│           └── nav.html
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_database.py
│   ├── test_config.py
│   ├── test_auth_password.py
│   ├── test_auth_session.py
│   ├── test_auth_api_key.py
│   ├── test_auth_csrf.py
│   ├── test_auth_deps.py
│   ├── test_setup_route.py
│   ├── test_proxy.py
│   ├── test_gpu.py
│   ├── test_status.py
│   ├── test_admin_keys.py
│   ├── test_admin_models.py
│   ├── test_admin_config.py
│   ├── test_runpod.py
│   └── test_watchdog.py
└── s6-overlay/
    └── s6-rc.d/
        ├── user/contents.d/{ollama,fastapi}
        ├── ollama/{type,run}
        └── fastapi/{type,run,dependencies.d/ollama}
```

---

## Global Conventions

- **British English** in all code, comments, identifiers and user-facing strings (`colour`, `behaviour`, `LICENCE`, `authorise`, …).
- **No emojis** anywhere.
- **Commits**: imperative free-form, one per task step that ends in "Commit". No Conventional Commits prefix required.
- **TDD**: each behaviour is introduced test-first. Run the test, see it fail for the expected reason, then implement.
- **Run tests with**: `uv run pytest -q` (everything) or `uv run pytest tests/test_X.py -v` (one file).
- **Async test config**: `pytest-asyncio` in `asyncio_mode = "auto"`. No `@pytest.mark.asyncio` needed.
- **Every test uses an isolated temp SQLite file**, injected via fixture — never the real DB.
- **HTTP upstream mocking**: `respx` for any test that would otherwise hit Ollama or RunPod.
- **Clock control**: `freezegun.freeze_time(...)` for anything that depends on `datetime.utcnow()` (watchdog, session expiry).

---

## Task 1 — Project scaffold

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `.dockerignore`
- Create: `app/__init__.py`
- Create: `app/routers/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/conftest.py` (empty placeholder)

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[project]
name = "chatsune-ollama-runpod-integration"
version = "0.1.0"
description = "Authenticated Ollama gateway with auto-shutdown for RunPod GPU pods"
requires-python = ">=3.12"
license = { text = "GPL-3.0-or-later" }
authors = [{ name = "Chris" }]
dependencies = [
    "fastapi>=0.115",
    "uvicorn[standard]>=0.32",
    "jinja2>=3.1",
    "python-multipart>=0.0.12",
    "aiosqlite>=0.20",
    "httpx>=0.28",
    "argon2-cffi>=23.1",
    "itsdangerous>=2.2",
]

[dependency-groups]
dev = [
    "pytest>=8.3",
    "pytest-asyncio>=0.24",
    "respx>=0.22",
    "freezegun>=1.5",
    "httpx>=0.28",
]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
addopts = "-ra"

[tool.uv]
package = false
```

- [ ] **Step 2: Create `.gitignore`**

```gitignore
# Python
__pycache__/
*.py[cod]
*.egg-info/
.venv/
.pytest_cache/

# uv
.uv-cache/

# Runtime
/workspace/
*.db
*.db-journal

# Editors
.idea/
.vscode/

# OS
.DS_Store
Thumbs.db

# Obsidian state (vault settings are kept)
obsidian/.obsidian/workspace*.json
obsidian/.obsidian/cache
```

- [ ] **Step 3: Create `.dockerignore`**

```dockerignore
.git
.github
.venv
__pycache__
*.py[cod]
.pytest_cache
tests
docs
obsidian
*.md
!README.md
.env
.env.*
!.env.example
```

- [ ] **Step 4: Create package init files**

`app/__init__.py`, `app/routers/__init__.py`, `tests/__init__.py` — each an empty file.

`tests/conftest.py`:

```python
"""Shared pytest fixtures — populated in later tasks."""
```

- [ ] **Step 5: Install dependencies and lock**

Run: `uv sync`
Expected: creates `.venv/`, `uv.lock`. No errors.

- [ ] **Step 6: Smoke-test the toolchain**

Run: `uv run pytest --collect-only`
Expected: "collected 0 items" (no tests yet, but pytest ran successfully).

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml uv.lock .gitignore .dockerignore app tests
git commit -m "Scaffold Python project with uv and pytest"
```

---

## Task 2 — Database foundation

**Files:**
- Create: `app/database.py`
- Create: `tests/test_database.py`
- Modify: `tests/conftest.py`

Module responsibility: opening an aiosqlite connection, running the schema migration on first start, and exposing a single `Database` class that holds the connection for the FastAPI app lifespan. All higher-level query helpers go here too (keeping everything SQL-touching in one file).

- [ ] **Step 1: Write the first failing test for schema creation**

`tests/conftest.py`:

```python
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
```

`tests/test_database.py`:

```python
async def test_schema_creates_expected_tables(db):
    cursor = await db.conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
    )
    rows = await cursor.fetchall()
    names = [row[0] for row in rows]
    assert names == ["api_keys", "config", "users"]
```

- [ ] **Step 2: Run — expect ImportError**

Run: `uv run pytest tests/test_database.py -v`
Expected: collection error / ImportError (`app.database` does not exist).

- [ ] **Step 3: Implement `app/database.py` minimally**

```python
"""SQLite persistence layer using aiosqlite directly — no ORM."""
from __future__ import annotations

import aiosqlite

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
        self.conn = await aiosqlite.connect(self.path)
        self.conn.row_factory = aiosqlite.Row
        await self.conn.executescript(SCHEMA)
        await self.conn.commit()

    async def close(self) -> None:
        if self.conn is not None:
            await self.conn.close()
            self.conn = None
```

- [ ] **Step 4: Run — expect pass**

Run: `uv run pytest tests/test_database.py -v`
Expected: `test_schema_creates_expected_tables PASSED`.

- [ ] **Step 5: Add idempotency test**

```python
async def test_schema_is_idempotent(tmp_path):
    from app.database import Database
    path = str(tmp_path / "idem.db")
    for _ in range(2):
        db = Database(path)
        await db.connect()
        await db.close()
    db = Database(path)
    await db.connect()
    cursor = await db.conn.execute("SELECT COUNT(*) FROM users")
    (count,) = await cursor.fetchone()
    assert count == 0
    await db.close()
```

- [ ] **Step 6: Run — expect pass (no code change needed)**

Run: `uv run pytest tests/test_database.py -v`
Expected: both tests pass (`CREATE TABLE IF NOT EXISTS` makes this work).

- [ ] **Step 7: Add `/workspace/db/` auto-create test**

```python
async def test_connect_creates_parent_directory(tmp_path):
    from app.database import Database
    nested = tmp_path / "deep" / "nested" / "core.db"
    db = Database(str(nested))
    await db.connect()
    assert nested.exists()
    await db.close()
```

- [ ] **Step 8: Run — expect fail**

Run: `uv run pytest tests/test_database.py::test_connect_creates_parent_directory -v`
Expected: `sqlite3.OperationalError: unable to open database file`.

- [ ] **Step 9: Implement parent-directory creation**

In `app/database.py`, update `connect`:

```python
import os

    async def connect(self) -> None:
        parent = os.path.dirname(self.path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self.conn = await aiosqlite.connect(self.path)
        self.conn.row_factory = aiosqlite.Row
        await self.conn.executescript(SCHEMA)
        await self.conn.commit()
```

- [ ] **Step 10: Run — expect pass**

Run: `uv run pytest tests/test_database.py -v`
Expected: three tests pass.

- [ ] **Step 11: Commit**

```bash
git add app/database.py tests/test_database.py tests/conftest.py
git commit -m "Add SQLite schema bootstrap with aiosqlite"
```

---

## Task 3 — Users & API-keys CRUD

**Files:**
- Modify: `app/database.py`
- Modify: `tests/test_database.py`

All DB access goes through typed helper methods on `Database`. Plain `dict`/`Row` return types — no ORM, no dataclasses here.

- [ ] **Step 1: Test — create & fetch a user**

Add to `tests/test_database.py`:

```python
async def test_create_and_fetch_user(db):
    user_id = await db.create_user(
        username="admin", password_hash="argon2$...stub..."
    )
    assert user_id == 1

    row = await db.get_user_by_username("admin")
    assert row is not None
    assert row["username"] == "admin"
    assert row["password_hash"] == "argon2$...stub..."
    assert row["is_admin"] == 1
    assert row["created_at"]


async def test_has_any_user(db):
    assert await db.has_any_user() is False
    await db.create_user(username="admin", password_hash="x")
    assert await db.has_any_user() is True
```

- [ ] **Step 2: Run — expect fail**

Run: `uv run pytest tests/test_database.py -v`
Expected: `AttributeError: 'Database' object has no attribute 'create_user'`.

- [ ] **Step 3: Implement user helpers**

Add to `app/database.py`:

```python
from datetime import datetime, timezone


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    # ... (existing) ...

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

    async def get_user_by_username(self, username: str):
        cursor = await self.conn.execute(
            "SELECT * FROM users WHERE username = ?", (username,)
        )
        return await cursor.fetchone()

    async def get_user_by_id(self, user_id: int):
        cursor = await self.conn.execute(
            "SELECT * FROM users WHERE id = ?", (user_id,)
        )
        return await cursor.fetchone()
```

- [ ] **Step 4: Run — expect pass**

Run: `uv run pytest tests/test_database.py -v`
Expected: all tests pass.

- [ ] **Step 5: Test — API-keys helpers**

```python
async def test_api_key_crud(db):
    key_id = await db.create_api_key(
        name="Chatsune prod", key_hash="abc123", key_prefix="cori_ab"
    )
    assert key_id == 1

    rows = await db.list_api_keys()
    assert len(rows) == 1
    assert rows[0]["name"] == "Chatsune prod"
    assert rows[0]["key_prefix"] == "cori_ab"
    assert rows[0]["last_used_at"] is None

    row = await db.get_api_key_by_hash("abc123")
    assert row is not None
    assert row["id"] == key_id

    await db.touch_api_key_last_used(key_id)
    row = await db.get_api_key_by_hash("abc123")
    assert row["last_used_at"] is not None

    await db.delete_api_key(key_id)
    assert await db.list_api_keys() == []
```

- [ ] **Step 6: Run — expect fail**

Run: `uv run pytest tests/test_database.py::test_api_key_crud -v`

- [ ] **Step 7: Implement API-key helpers**

```python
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

    async def list_api_keys(self) -> list:
        cursor = await self.conn.execute(
            "SELECT * FROM api_keys ORDER BY created_at DESC"
        )
        return list(await cursor.fetchall())

    async def get_api_key_by_hash(self, key_hash: str):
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
```

- [ ] **Step 8: Run — expect pass**

Run: `uv run pytest tests/test_database.py -v`

- [ ] **Step 9: Test — config key-value helpers**

```python
async def test_config_set_get_and_delete(db):
    assert await db.get_config_value("shutdown_after_minutes") is None
    await db.set_config_value("shutdown_after_minutes", "15")
    assert await db.get_config_value("shutdown_after_minutes") == "15"
    await db.set_config_value("shutdown_after_minutes", "30")
    assert await db.get_config_value("shutdown_after_minutes") == "30"
    await db.delete_config_value("shutdown_after_minutes")
    assert await db.get_config_value("shutdown_after_minutes") is None


async def test_config_many(db):
    await db.set_config_value("a", "1")
    await db.set_config_value("b", "2")
    all_values = await db.get_all_config()
    assert all_values == {"a": "1", "b": "2"}
```

- [ ] **Step 10: Run — expect fail**

- [ ] **Step 11: Implement config helpers**

```python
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
```

- [ ] **Step 12: Run — expect pass**

- [ ] **Step 13: Commit**

```bash
git add app/database.py tests/test_database.py
git commit -m "Add CRUD helpers for users, API keys, and config"
```

---

## Task 4 — Config settings (env + DB precedence)

**Files:**
- Create: `app/config.py`
- Create: `tests/test_config.py`

`Settings` is a small frozen dataclass. Two entry points:
- `Settings.from_env()` — plain env defaults, used at process start.
- `Settings.resolved(db)` — reads the `config` table and applies DB-over-env precedence for admin-editable keys.

Truly internal values (DB path, port, workspace root) stay env-only.

- [ ] **Step 1: Test — `from_env` reads defaults**

`tests/test_config.py`:

```python
import os
from unittest.mock import patch

from app.config import Settings


def test_from_env_defaults():
    with patch.dict(os.environ, {}, clear=True):
        s = Settings.from_env()
    assert s.ollama_models == "/workspace/ollama"
    assert s.db_path == "/workspace/db/core.db"
    assert s.port == 8000
    assert s.shutdown_after_minutes == 15
    assert s.runpod_pod_id is None
    assert s.runpod_api_key is None


def test_from_env_overrides():
    env = {
        "DB_PATH": "/tmp/x.db",
        "PORT": "9001",
        "SHUTDOWN_AFTER_MINUTES": "30",
        "RUNPOD_POD_ID": "pod-abc",
        "RUNPOD_API_KEY": "rk-secret",
    }
    with patch.dict(os.environ, env, clear=True):
        s = Settings.from_env()
    assert s.db_path == "/tmp/x.db"
    assert s.port == 9001
    assert s.shutdown_after_minutes == 30
    assert s.runpod_pod_id == "pod-abc"
    assert s.runpod_api_key == "rk-secret"
```

- [ ] **Step 2: Run — expect ImportError**

- [ ] **Step 3: Implement `Settings.from_env`**

`app/config.py`:

```python
"""Environment + DB-backed configuration."""
from __future__ import annotations

import os
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Settings:
    # Env-only (internal plumbing)
    ollama_models: str = "/workspace/ollama"
    db_path: str = "/workspace/db/core.db"
    port: int = 8000
    # Admin-editable (env = first-run default, DB wins thereafter)
    shutdown_after_minutes: int = 15
    runpod_pod_id: str | None = None
    runpod_api_key: str | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            ollama_models=os.getenv("OLLAMA_MODELS", "/workspace/ollama"),
            db_path=os.getenv("DB_PATH", "/workspace/db/core.db"),
            port=int(os.getenv("PORT", "8000")),
            shutdown_after_minutes=int(
                os.getenv("SHUTDOWN_AFTER_MINUTES", "15")
            ),
            runpod_pod_id=os.getenv("RUNPOD_POD_ID") or None,
            runpod_api_key=os.getenv("RUNPOD_API_KEY") or None,
        )
```

- [ ] **Step 4: Run — expect pass**

- [ ] **Step 5: Test — DB precedence**

```python
async def test_resolved_db_overrides_env(db):
    env = {"SHUTDOWN_AFTER_MINUTES": "30", "RUNPOD_POD_ID": "pod-env"}
    with patch.dict(os.environ, env, clear=True):
        base = Settings.from_env()

    r = await base.resolved(db)
    assert r.shutdown_after_minutes == 30
    assert r.runpod_pod_id == "pod-env"

    await db.set_config_value("shutdown_after_minutes", "5")
    await db.set_config_value("runpod_pod_id", "pod-db")
    await db.set_config_value("runpod_api_key", "rk-db")

    r = await base.resolved(db)
    assert r.shutdown_after_minutes == 5
    assert r.runpod_pod_id == "pod-db"
    assert r.runpod_api_key == "rk-db"


async def test_resolved_invalid_int_in_db_falls_back_to_env(db):
    with patch.dict(os.environ, {"SHUTDOWN_AFTER_MINUTES": "20"}, clear=True):
        base = Settings.from_env()
    await db.set_config_value("shutdown_after_minutes", "not-a-number")
    r = await base.resolved(db)
    assert r.shutdown_after_minutes == 20
```

- [ ] **Step 6: Run — expect fail (`resolved` missing)**

- [ ] **Step 7: Implement `resolved`**

```python
    async def resolved(self, db) -> "Settings":
        values = await db.get_all_config()
        shutdown = self.shutdown_after_minutes
        raw = values.get("shutdown_after_minutes")
        if raw is not None:
            try:
                shutdown = int(raw)
            except ValueError:
                pass
        return replace(
            self,
            shutdown_after_minutes=shutdown,
            runpod_pod_id=values.get("runpod_pod_id") or self.runpod_pod_id,
            runpod_api_key=values.get("runpod_api_key") or self.runpod_api_key,
        )
```

- [ ] **Step 8: Run — expect pass**

- [ ] **Step 9: Commit**

```bash
git add app/config.py tests/test_config.py
git commit -m "Add settings with env defaults and DB override"
```

---

## Task 5 — Password hashing (argon2id)

**Files:**
- Create: `app/auth.py`
- Create: `tests/test_auth_password.py`

- [ ] **Step 1: Test — hash + verify round-trip**

`tests/test_auth_password.py`:

```python
from app.auth import hash_password, verify_password


def test_hash_is_not_plaintext():
    h = hash_password("hunter2")
    assert h != "hunter2"
    assert h.startswith("$argon2id$")


def test_verify_correct_password():
    h = hash_password("hunter2")
    assert verify_password(h, "hunter2") is True


def test_verify_wrong_password():
    h = hash_password("hunter2")
    assert verify_password(h, "wrong") is False


def test_verify_rejects_malformed_hash():
    assert verify_password("not-a-hash", "anything") is False
```

- [ ] **Step 2: Run — expect ImportError**

- [ ] **Step 3: Implement password helpers**

`app/auth.py`:

```python
"""Authentication primitives: passwords, sessions, API keys, CSRF."""
from __future__ import annotations

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError

_hasher = PasswordHasher()


def hash_password(plain: str) -> str:
    return _hasher.hash(plain)


def verify_password(hashed: str, plain: str) -> bool:
    try:
        _hasher.verify(hashed, plain)
        return True
    except (VerifyMismatchError, InvalidHashError, Exception):
        return False
```

- [ ] **Step 4: Run — expect pass**

- [ ] **Step 5: Commit**

```bash
git add app/auth.py tests/test_auth_password.py
git commit -m "Add argon2id password hashing helpers"
```

---

## Task 6 — Session-secret bootstrap & cookie signing

**Files:**
- Modify: `app/auth.py`
- Create: `tests/test_auth_session.py`

- [ ] **Step 1: Test — secret is auto-generated and stable**

```python
from app.auth import get_or_create_session_secret


async def test_session_secret_is_generated_once(db):
    s1 = await get_or_create_session_secret(db)
    s2 = await get_or_create_session_secret(db)
    assert s1 == s2
    assert len(s1) >= 32
```

- [ ] **Step 2: Run — expect ImportError**

- [ ] **Step 3: Implement**

Append to `app/auth.py`:

```python
import secrets

SESSION_SECRET_KEY = "session_secret"


async def get_or_create_session_secret(db) -> str:
    value = await db.get_config_value(SESSION_SECRET_KEY)
    if value:
        return value
    value = secrets.token_urlsafe(32)
    await db.set_config_value(SESSION_SECRET_KEY, value)
    return value
```

- [ ] **Step 4: Run — expect pass**

- [ ] **Step 5: Test — session token round-trip + expiry**

```python
from freezegun import freeze_time

from app.auth import SESSION_MAX_AGE_SECONDS, sign_session, verify_session


def test_session_sign_and_verify_round_trip():
    token = sign_session(secret="x" * 40, user_id=42)
    assert verify_session(secret="x" * 40, token=token) == 42


def test_session_wrong_secret_rejects():
    token = sign_session(secret="x" * 40, user_id=42)
    assert verify_session(secret="y" * 40, token=token) is None


def test_session_tampered_rejects():
    token = sign_session(secret="x" * 40, user_id=42)
    tampered = token[:-1] + ("A" if token[-1] != "A" else "B")
    assert verify_session(secret="x" * 40, token=tampered) is None


def test_session_expires():
    with freeze_time("2026-04-14 12:00:00"):
        token = sign_session(secret="x" * 40, user_id=42)
    with freeze_time("2026-04-14 12:00:00") as frozen:
        frozen.tick(delta=SESSION_MAX_AGE_SECONDS + 1)
        assert verify_session(secret="x" * 40, token=token) is None
```

- [ ] **Step 6: Run — expect ImportError**

- [ ] **Step 7: Implement session signing**

```python
from itsdangerous import BadSignature, SignatureExpired, TimestampSigner

SESSION_MAX_AGE_SECONDS = 60 * 60 * 24 * 7
SESSION_COOKIE_NAME = "cori_session"


def _signer(secret: str) -> TimestampSigner:
    return TimestampSigner(secret, salt="cori.session")


def sign_session(*, secret: str, user_id: int) -> str:
    return _signer(secret).sign(str(user_id).encode("ascii")).decode("ascii")


def verify_session(*, secret: str, token: str) -> int | None:
    try:
        raw = _signer(secret).unsign(token, max_age=SESSION_MAX_AGE_SECONDS)
    except (BadSignature, SignatureExpired):
        return None
    try:
        return int(raw.decode("ascii"))
    except (ValueError, UnicodeDecodeError):
        return None
```

- [ ] **Step 8: Run — expect pass**

- [ ] **Step 9: Commit**

```bash
git add app/auth.py tests/test_auth_session.py
git commit -m "Add session secret bootstrap and signed session cookies"
```

---

## Task 7 — API-key generation & verification

**Files:**
- Modify: `app/auth.py`
- Create: `tests/test_auth_api_key.py`

Keys look like `cori_<43 url-safe base64 chars>`. The first 8 characters form the prefix.

- [ ] **Step 1: Test**

```python
from app.auth import API_KEY_PREFIX, generate_api_key, hash_api_key


def test_generate_api_key_shape():
    key, prefix = generate_api_key()
    assert key.startswith(API_KEY_PREFIX)
    assert prefix == key[:8]
    assert len(key) >= 40
    other, _ = generate_api_key()
    assert other != key


def test_hash_api_key_is_deterministic():
    key = "cori_deadbeef" + "x" * 30
    assert hash_api_key(key) == hash_api_key(key)
    assert hash_api_key(key) != hash_api_key(key + "!")
    assert len(hash_api_key(key)) == 64
```

- [ ] **Step 2: Run — expect ImportError**

- [ ] **Step 3: Implement**

Append to `app/auth.py`:

```python
import hashlib

API_KEY_PREFIX = "cori_"


def generate_api_key() -> tuple[str, str]:
    key = API_KEY_PREFIX + secrets.token_urlsafe(32)
    return key, key[:8]


def hash_api_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()
```

- [ ] **Step 4: Run — expect pass**

- [ ] **Step 5: Commit**

```bash
git add app/auth.py tests/test_auth_api_key.py
git commit -m "Add API key generation and SHA-256 hashing helpers"
```

---

## Task 8 — CSRF tokens

**Files:**
- Modify: `app/auth.py`
- Create: `tests/test_auth_csrf.py`

HMAC-signed, carries no claims beyond the user id, lifetime 1 hour.

- [ ] **Step 1: Test**

```python
from freezegun import freeze_time

from app.auth import CSRF_MAX_AGE_SECONDS, issue_csrf_token, verify_csrf_token


def test_csrf_round_trip():
    token = issue_csrf_token(secret="x" * 40, user_id=7)
    assert verify_csrf_token(secret="x" * 40, user_id=7, token=token) is True


def test_csrf_rejects_wrong_user_id():
    token = issue_csrf_token(secret="x" * 40, user_id=7)
    assert verify_csrf_token(secret="x" * 40, user_id=8, token=token) is False


def test_csrf_rejects_wrong_secret():
    token = issue_csrf_token(secret="x" * 40, user_id=7)
    assert verify_csrf_token(secret="y" * 40, user_id=7, token=token) is False


def test_csrf_expires():
    with freeze_time("2026-04-14 12:00:00"):
        token = issue_csrf_token(secret="x" * 40, user_id=7)
    with freeze_time("2026-04-14 12:00:00") as f:
        f.tick(delta=CSRF_MAX_AGE_SECONDS + 1)
        assert verify_csrf_token(secret="x" * 40, user_id=7, token=token) is False
```

- [ ] **Step 2: Run — expect ImportError**

- [ ] **Step 3: Implement**

```python
CSRF_MAX_AGE_SECONDS = 60 * 60


def _csrf_signer(secret: str) -> TimestampSigner:
    return TimestampSigner(secret, salt="cori.csrf")


def issue_csrf_token(*, secret: str, user_id: int) -> str:
    return _csrf_signer(secret).sign(str(user_id).encode("ascii")).decode("ascii")


def verify_csrf_token(*, secret: str, user_id: int, token: str) -> bool:
    try:
        raw = _csrf_signer(secret).unsign(token, max_age=CSRF_MAX_AGE_SECONDS)
    except (BadSignature, SignatureExpired):
        return False
    try:
        return int(raw.decode("ascii")) == user_id
    except (ValueError, UnicodeDecodeError):
        return False
```

- [ ] **Step 4: Run — expect pass**

- [ ] **Step 5: Commit**

```bash
git add app/auth.py tests/test_auth_csrf.py
git commit -m "Add HMAC-based CSRF tokens for admin forms"
```

---

## Task 9 — Auth dependencies (session + bearer)

**Files:**
- Modify: `app/auth.py`
- Create: `tests/test_auth_deps.py`

Two pure-function verifiers used by the route-level dependencies later:

- `verify_bearer_key(db, authorization)` → api_key row or None. Updates `last_used_at` on success.
- `verify_session_cookie(db, secret, cookie)` → user row or None.

- [ ] **Step 1: Test — bearer**

```python
from app.auth import (
    generate_api_key, hash_api_key, hash_password,
    sign_session, verify_bearer_key, verify_session_cookie,
)


async def test_verify_bearer_key_happy_path(db):
    key, prefix = generate_api_key()
    key_id = await db.create_api_key(
        name="t", key_hash=hash_api_key(key), key_prefix=prefix
    )
    row = await verify_bearer_key(db=db, authorization=f"Bearer {key}")
    assert row is not None and row["id"] == key_id


async def test_verify_bearer_key_missing_header(db):
    assert await verify_bearer_key(db=db, authorization=None) is None


async def test_verify_bearer_key_wrong_scheme(db):
    assert await verify_bearer_key(db=db, authorization="Basic abc") is None


async def test_verify_bearer_key_unknown_key(db):
    assert await verify_bearer_key(
        db=db, authorization="Bearer cori_unknown"
    ) is None


async def test_verify_bearer_key_updates_last_used(db):
    key, prefix = generate_api_key()
    await db.create_api_key(
        name="t", key_hash=hash_api_key(key), key_prefix=prefix
    )
    row_before = await db.get_api_key_by_hash(hash_api_key(key))
    assert row_before["last_used_at"] is None
    await verify_bearer_key(db=db, authorization=f"Bearer {key}")
    row_after = await db.get_api_key_by_hash(hash_api_key(key))
    assert row_after["last_used_at"] is not None
```

- [ ] **Step 2: Run — expect ImportError**

- [ ] **Step 3: Implement `verify_bearer_key`**

Append to `app/auth.py`:

```python
async def verify_bearer_key(*, db, authorization: str | None):
    if not authorization:
        return None
    scheme, _, raw = authorization.partition(" ")
    if scheme.lower() != "bearer" or not raw:
        return None
    row = await db.get_api_key_by_hash(hash_api_key(raw.strip()))
    if row is None:
        return None
    await db.touch_api_key_last_used(row["id"])
    return row
```

- [ ] **Step 4: Run — expect pass**

- [ ] **Step 5: Test — session cookie**

```python
async def test_verify_session_cookie_happy_path(db):
    user_id = await db.create_user(
        username="admin", password_hash=hash_password("x" * 10)
    )
    secret = "s" * 40
    token = sign_session(secret=secret, user_id=user_id)
    row = await verify_session_cookie(db=db, secret=secret, cookie=token)
    assert row is not None and row["id"] == user_id


async def test_verify_session_cookie_missing(db):
    assert await verify_session_cookie(
        db=db, secret="s" * 40, cookie=None
    ) is None


async def test_verify_session_cookie_bad_signature(db):
    assert await verify_session_cookie(
        db=db, secret="s" * 40, cookie="garbage"
    ) is None


async def test_verify_session_cookie_user_gone(db):
    token = sign_session(secret="s" * 40, user_id=999)
    assert await verify_session_cookie(
        db=db, secret="s" * 40, cookie=token
    ) is None
```

- [ ] **Step 6: Run — expect ImportError**

- [ ] **Step 7: Implement**

```python
async def verify_session_cookie(*, db, secret: str, cookie: str | None):
    if not cookie:
        return None
    user_id = verify_session(secret=secret, token=cookie)
    if user_id is None:
        return None
    return await db.get_user_by_id(user_id)
```

- [ ] **Step 8: Run — expect pass**

- [ ] **Step 9: Commit**

```bash
git add app/auth.py tests/test_auth_deps.py
git commit -m "Add bearer and session verification helpers"
```

---

## Task 10 — FastAPI app skeleton + lifespan

**Files:**
- Create: `app/main.py`
- Modify: `tests/conftest.py`
- Create: `tests/test_main.py`

`create_app(db=None)` — if `db` is provided (tests), use it directly and do not own it; otherwise open a new Database in the lifespan.

- [ ] **Step 1: Test**

Add to `tests/conftest.py`:

```python
from httpx import ASGITransport, AsyncClient


@pytest.fixture
async def client(db, tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", db.path)
    from app.main import create_app
    app = create_app(db=db)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        c._transport = transport  # expose for session-secret access in tests
        yield c
```

`tests/test_main.py`:

```python
async def test_root_redirects_to_setup_without_user(client):
    resp = await client.get("/", follow_redirects=False)
    assert resp.status_code in (302, 307)
    assert resp.headers["location"] == "/setup"


async def test_health_endpoint(client):
    resp = await client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
```

- [ ] **Step 2: Run — expect ImportError**

- [ ] **Step 3: Implement**

`app/main.py`:

```python
"""FastAPI application factory and lifespan."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.auth import get_or_create_session_secret
from app.config import Settings
from app.database import Database

_THIS_DIR = Path(__file__).parent
TEMPLATES_DIR = _THIS_DIR / "templates"
STATIC_DIR = _THIS_DIR / "static"


def create_app(*, db: Database | None = None) -> FastAPI:
    settings = Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owned_db = db is None
        if owned_db:
            app.state.db = Database(settings.db_path)
            await app.state.db.connect()
        else:
            app.state.db = db
        app.state.settings = settings
        app.state.session_secret = await get_or_create_session_secret(
            app.state.db
        )
        app.state.templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
        try:
            yield
        finally:
            if owned_db:
                await app.state.db.close()

    app = FastAPI(title="Chatsune CORI Gateway", lifespan=lifespan)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/healthz")
    async def healthz():
        return JSONResponse({"status": "ok"})

    @app.get("/")
    async def root():
        if not await app.state.db.has_any_user():
            return RedirectResponse("/setup", status_code=307)
        return RedirectResponse("/admin", status_code=307)

    return app
```

- [ ] **Step 4: Create required directories**

```bash
mkdir -p app/templates/admin app/templates/partials app/static
touch app/static/.gitkeep
```

- [ ] **Step 5: Run — expect pass**

Run: `uv run pytest tests/test_main.py -v`

- [ ] **Step 6: Commit**

```bash
git add app/main.py app/static app/templates tests/test_main.py tests/conftest.py
git commit -m "Add FastAPI app factory with lifespan and health endpoint"
```

---

## Task 11 — `/setup` first-run flow

**Files:**
- Create: `app/routers/setup.py`
- Create: `app/templates/base.html`
- Create: `app/templates/setup.html`
- Create: `app/static/app.css`
- Modify: `app/main.py`
- Create: `tests/test_setup_route.py`

- [ ] **Step 1: Tests**

```python
async def test_get_setup_shows_form(client):
    resp = await client.get("/setup")
    assert resp.status_code == 200
    assert "<form" in resp.text
    assert "username" in resp.text
    assert "password" in resp.text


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


async def test_post_setup_rejects_empty(client):
    resp = await client.post(
        "/setup", data={"username": "", "password": ""}
    )
    assert resp.status_code == 400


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
```

- [ ] **Step 2: Run — expect 404s**

- [ ] **Step 3: Create `app/templates/base.html`**

```html
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{% block title %}CORI{% endblock %}</title>
  <link rel="stylesheet" href="/static/app.css">
</head>
<body>
  {% block body %}{% endblock %}
</body>
</html>
```

- [ ] **Step 4: Create `app/templates/setup.html`**

```html
{% extends "base.html" %}
{% block title %}Set up admin — CORI{% endblock %}
{% block body %}
<main class="card">
  <h1>First-run setup</h1>
  <p>Create the single admin account. This page disappears afterwards.</p>
  {% if error %}<p class="error">{{ error }}</p>{% endif %}
  <form method="post" action="/setup">
    <label>Username<input type="text" name="username" required autofocus></label>
    <label>Password<input type="password" name="password" minlength="8" required></label>
    <button type="submit">Create admin</button>
  </form>
</main>
{% endblock %}
```

- [ ] **Step 5: Create `app/static/app.css`**

```css
:root { color-scheme: light dark; }
body { font-family: system-ui, sans-serif; margin: 0; padding: 2rem;
       background: Canvas; color: CanvasText; }
.card { max-width: 30rem; margin: 0 auto; padding: 2rem;
        border: 1px solid color-mix(in srgb, CanvasText 20%, transparent);
        border-radius: 0.5rem; }
label { display: block; margin: 0.75rem 0; }
label input, label select, label textarea { display: block; width: 100%;
                                             margin-top: 0.25rem; padding: 0.5rem; }
button { padding: 0.5rem 1rem; cursor: pointer; }
.error { color: #c33; }
table { width: 100%; border-collapse: collapse; }
th, td { text-align: left; padding: 0.5rem; border-bottom: 1px solid
         color-mix(in srgb, CanvasText 10%, transparent); }
nav { display: flex; gap: 1rem; margin-bottom: 1rem; }
nav a { text-decoration: none; }
.pill { display: inline-block; padding: 0.1rem 0.5rem; border-radius: 999px;
        background: color-mix(in srgb, CanvasText 10%, transparent);
        font-size: 0.875rem; }
.key-display { font-family: ui-monospace, monospace; padding: 1rem;
               background: color-mix(in srgb, CanvasText 8%, transparent);
               border-radius: 0.25rem; word-break: break-all; }
```

- [ ] **Step 6: Implement the router**

`app/routers/setup.py`:

```python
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
        "setup.html", {"request": request, "error": None}
    )


@router.post("/setup")
async def post_setup(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
):
    db = request.app.state.db
    if await db.has_any_user():
        raise HTTPException(status_code=404)
    if not username.strip() or len(password) < 8:
        return request.app.state.templates.TemplateResponse(
            "setup.html",
            {
                "request": request,
                "error": "Username required and password must be at least 8 characters.",
            },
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
```

- [ ] **Step 7: Wire the router into `app/main.py`**

After the `app = FastAPI(...)` line:

```python
    from app.routers import setup as setup_router
    app.include_router(setup_router.router)
```

- [ ] **Step 8: Run — expect pass**

Run: `uv run pytest tests/test_setup_route.py -v`

- [ ] **Step 9: Commit**

```bash
git add app/routers/setup.py app/templates/base.html app/templates/setup.html app/static/app.css app/main.py tests/test_setup_route.py
git commit -m "Implement first-run admin setup route and template"
```

---

## Task 12 — Ollama proxy (non-streaming)

**Files:**
- Create: `app/proxy.py`
- Create: `app/routers/api.py`
- Modify: `app/main.py`
- Create: `tests/test_proxy.py`

- [ ] **Step 1: Tests**

```python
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
```

- [ ] **Step 2: Run — expect fail**

- [ ] **Step 3: Implement `app/proxy.py`**

```python
"""Reverse proxy helpers for forwarding requests to a local Ollama."""
from __future__ import annotations

OLLAMA_BASE_URL = "http://127.0.0.1:11434"

_STRIP_REQUEST_HEADERS = {
    "host", "connection", "keep-alive", "transfer-encoding", "te",
    "trailer", "proxy-authorization", "proxy-authenticate", "upgrade",
    "authorization",
}

_STRIP_RESPONSE_HEADERS = {
    "connection", "keep-alive", "transfer-encoding", "te", "trailer",
    "upgrade", "content-length",
}


def filter_request_headers(headers) -> list[tuple[str, str]]:
    return [
        (k, v) for k, v in headers.items()
        if k.lower() not in _STRIP_REQUEST_HEADERS
    ]


def filter_response_headers(headers) -> dict[str, str]:
    return {
        k: v for k, v in headers.items()
        if k.lower() not in _STRIP_RESPONSE_HEADERS
    }
```

- [ ] **Step 4: Implement `app/routers/api.py`**

```python
"""Ollama reverse proxy under /api/*."""
from __future__ import annotations

import httpx
from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import Response

from app.auth import verify_bearer_key
from app.proxy import OLLAMA_BASE_URL, filter_request_headers, filter_response_headers

router = APIRouter()


@router.api_route(
    "/api/{path:path}",
    methods=["GET", "POST", "PUT", "DELETE", "HEAD", "PATCH"],
)
async def proxy(
    path: str,
    request: Request,
    authorization: str | None = Header(default=None),
):
    db = request.app.state.db
    key_row = await verify_bearer_key(db=db, authorization=authorization)
    if key_row is None:
        raise HTTPException(status_code=401, detail="invalid or missing API key")

    url = f"{OLLAMA_BASE_URL}/api/{path}"
    body = await request.body()
    headers = filter_request_headers(request.headers)

    async with httpx.AsyncClient(timeout=None) as client:
        upstream = await client.request(
            request.method, url,
            params=request.query_params,
            headers=headers, content=body,
        )

    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        headers=filter_response_headers(upstream.headers),
        media_type=upstream.headers.get("content-type"),
    )
```

- [ ] **Step 5: Wire the router**

In `app/main.py` `create_app`, after `setup_router`:

```python
    from app.routers import api as api_router
    app.include_router(api_router.router)
```

- [ ] **Step 6: Run — expect pass**

Run: `uv run pytest tests/test_proxy.py -v`

- [ ] **Step 7: Commit**

```bash
git add app/proxy.py app/routers/api.py app/main.py tests/test_proxy.py
git commit -m "Add bearer-authenticated Ollama proxy for non-streaming requests"
```

---

## Task 13 — Ollama proxy streaming + inference-timestamp update

**Files:**
- Modify: `app/routers/api.py`
- Modify: `tests/test_proxy.py`

- [ ] **Step 1: Tests**

```python
from datetime import datetime, timedelta, timezone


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
```

- [ ] **Step 2: Run — expect fail**

- [ ] **Step 3: Replace `app/routers/api.py`**

```python
"""Ollama reverse proxy under /api/*."""
from __future__ import annotations

from datetime import datetime, timezone

import httpx
from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.auth import verify_bearer_key
from app.proxy import OLLAMA_BASE_URL, filter_request_headers, filter_response_headers

router = APIRouter()

INFERENCE_PATHS = {"chat", "generate", "embeddings", "embed"}


def _is_inference(path: str) -> bool:
    first = path.split("/", 1)[0]
    return first in INFERENCE_PATHS


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@router.api_route(
    "/api/{path:path}",
    methods=["GET", "POST", "PUT", "DELETE", "HEAD", "PATCH"],
)
async def proxy(
    path: str,
    request: Request,
    authorization: str | None = Header(default=None),
):
    db = request.app.state.db
    key_row = await verify_bearer_key(db=db, authorization=authorization)
    if key_row is None:
        raise HTTPException(status_code=401, detail="invalid or missing API key")

    inference = _is_inference(path)
    if inference:
        await db.set_config_value("last_inference_at", _now_iso())

    url = f"{OLLAMA_BASE_URL}/api/{path}"
    body = await request.body()
    headers = filter_request_headers(request.headers)

    client = httpx.AsyncClient(timeout=None)
    try:
        req = client.build_request(
            request.method, url,
            params=request.query_params,
            headers=headers, content=body,
        )
        upstream = await client.send(req, stream=True)
    except Exception:
        await client.aclose()
        raise

    async def body_iter():
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            await upstream.aclose()
            await client.aclose()
            if inference:
                await db.set_config_value("last_inference_at", _now_iso())

    return StreamingResponse(
        body_iter(),
        status_code=upstream.status_code,
        headers=filter_response_headers(upstream.headers),
        media_type=upstream.headers.get("content-type"),
    )
```

- [ ] **Step 4: Run — expect pass**

- [ ] **Step 5: Commit**

```bash
git add app/routers/api.py tests/test_proxy.py
git commit -m "Stream Ollama responses and update inference timestamp twice per request"
```

---

## Task 14 — GPU helper with graceful degradation

**Files:**
- Create: `app/gpu.py`
- Create: `tests/test_gpu.py`

- [ ] **Step 1: Tests**

```python
from unittest.mock import AsyncMock, patch

from app.gpu import read_gpu_info


async def test_read_gpu_info_parses_csv():
    proc = AsyncMock()
    proc.returncode = 0
    proc.communicate.return_value = (
        b"NVIDIA RTX 4090, 4096, 24564, 12\nNVIDIA RTX 4090, 2048, 24564, 3\n",
        b"",
    )
    with patch(
        "asyncio.create_subprocess_exec", AsyncMock(return_value=proc)
    ):
        data = await read_gpu_info()
    assert data == {
        "gpus": [
            {"name": "NVIDIA RTX 4090", "memory_used_mib": 4096,
             "memory_total_mib": 24564, "utilization_percent": 12},
            {"name": "NVIDIA RTX 4090", "memory_used_mib": 2048,
             "memory_total_mib": 24564, "utilization_percent": 3},
        ]
    }


async def test_read_gpu_info_returns_unavailable_when_binary_missing():
    with patch(
        "asyncio.create_subprocess_exec",
        AsyncMock(side_effect=FileNotFoundError),
    ):
        assert await read_gpu_info() == {"gpu": "unavailable"}


async def test_read_gpu_info_returns_unavailable_on_non_zero_exit():
    proc = AsyncMock()
    proc.returncode = 9
    proc.communicate.return_value = (b"", b"failed")
    with patch(
        "asyncio.create_subprocess_exec", AsyncMock(return_value=proc)
    ):
        assert await read_gpu_info() == {"gpu": "unavailable"}
```

- [ ] **Step 2: Run — expect ImportError**

- [ ] **Step 3: Implement**

`app/gpu.py`:

```python
"""GPU info via nvidia-smi with graceful degradation."""
from __future__ import annotations

import asyncio

_QUERY = "name,memory.used,memory.total,utilization.gpu"
_ARGS = [
    "nvidia-smi",
    f"--query-gpu={_QUERY}",
    "--format=csv,noheader,nounits",
]


def _parse(csv_text: str) -> list[dict]:
    gpus = []
    for line in csv_text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        try:
            gpus.append({
                "name": parts[0],
                "memory_used_mib": int(parts[1]),
                "memory_total_mib": int(parts[2]),
                "utilization_percent": int(parts[3]),
            })
        except ValueError:
            continue
    return gpus


async def read_gpu_info() -> dict:
    try:
        proc = await asyncio.create_subprocess_exec(
            *_ARGS,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except (FileNotFoundError, PermissionError):
        return {"gpu": "unavailable"}
    try:
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=5)
    except asyncio.TimeoutError:
        proc.kill()
        return {"gpu": "unavailable"}
    if proc.returncode != 0:
        return {"gpu": "unavailable"}
    return {"gpus": _parse(stdout.decode("utf-8", errors="replace"))}
```

- [ ] **Step 4: Run — expect pass**

- [ ] **Step 5: Commit**

```bash
git add app/gpu.py tests/test_gpu.py
git commit -m "Add GPU info helper with nvidia-smi and graceful degradation"
```

---

## Task 15 — `/status/*` routes

**Files:**
- Create: `app/routers/status.py`
- Modify: `app/main.py`
- Create: `tests/test_status.py`

Shared auth: bearer OR admin session. Three endpoints.

- [ ] **Step 1: Tests**

```python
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
```

- [ ] **Step 2: Run — expect 404s**

- [ ] **Step 3: Implement**

`app/routers/status.py`:

```python
"""System status endpoints: /status, /status/disk, /status/gpu."""
from __future__ import annotations

import os
import shutil
import time
from datetime import datetime, timezone

import httpx
from fastapi import APIRouter, Cookie, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from app.auth import (
    SESSION_COOKIE_NAME, verify_bearer_key, verify_session_cookie,
)
from app.gpu import read_gpu_info
from app.proxy import OLLAMA_BASE_URL

router = APIRouter()

WORKSPACE_ROOT = "/workspace"
_START_TIME = time.time()


async def _require_bearer_or_session(request, authorization, cori_session):
    db = request.app.state.db
    if await verify_bearer_key(db=db, authorization=authorization) is not None:
        return
    secret = request.app.state.session_secret
    if await verify_session_cookie(
        db=db, secret=secret, cookie=cori_session
    ) is not None:
        return
    raise HTTPException(status_code=401, detail="authentication required")


@router.get("/status")
async def status_overview(
    request: Request,
    authorization: str | None = Header(default=None),
    cori_session: str | None = Cookie(
        default=None, alias=SESSION_COOKIE_NAME
    ),
):
    await _require_bearer_or_session(request, authorization, cori_session)
    db = request.app.state.db
    settings = await request.app.state.settings.resolved(db)

    last_raw = await db.get_config_value("last_inference_at")
    now = datetime.now(timezone.utc)
    if last_raw:
        last = datetime.fromisoformat(last_raw.replace("Z", "+00:00"))
        idle = int((now - last).total_seconds())
    else:
        last = None
        idle = 0

    shutdown_after_s = settings.shutdown_after_minutes * 60
    shutdown_in = None
    if shutdown_after_s > 0 and last is not None:
        shutdown_in = max(shutdown_after_s - idle, 0)

    ollama_running = False
    try:
        async with httpx.AsyncClient(timeout=2) as c:
            r = await c.get(f"{OLLAMA_BASE_URL}/")
            ollama_running = r.status_code < 500
    except Exception:
        pass

    return {
        "ollama": "running" if ollama_running else "down",
        "last_inference_at": last_raw,
        "idle_seconds": idle,
        "shutdown_after_seconds": shutdown_after_s,
        "shutdown_in_seconds": shutdown_in,
        "uptime_seconds": int(time.time() - _START_TIME),
    }


@router.get("/status/disk")
async def status_disk(
    request: Request,
    authorization: str | None = Header(default=None),
    cori_session: str | None = Cookie(
        default=None, alias=SESSION_COOKIE_NAME
    ),
):
    await _require_bearer_or_session(request, authorization, cori_session)
    path = WORKSPACE_ROOT if os.path.exists(WORKSPACE_ROOT) else "/"
    usage = shutil.disk_usage(path)
    total_gb = round(usage.total / 1024**3, 2)
    used_gb = round(usage.used / 1024**3, 2)
    free_gb = round(usage.free / 1024**3, 2)
    pct = round((usage.used / usage.total) * 100, 2) if usage.total else 0.0
    return {
        "workspace": {
            "total_gb": total_gb, "used_gb": used_gb,
            "free_gb": free_gb, "percent_used": pct,
        }
    }


@router.get("/status/gpu")
async def status_gpu(
    request: Request,
    authorization: str | None = Header(default=None),
    cori_session: str | None = Cookie(
        default=None, alias=SESSION_COOKIE_NAME
    ),
):
    await _require_bearer_or_session(request, authorization, cori_session)
    return JSONResponse(await read_gpu_info())
```

- [ ] **Step 4: Wire the router**

In `app/main.py` `create_app`:

```python
    from app.routers import status as status_router
    app.include_router(status_router.router)
```

- [ ] **Step 5: Run — expect pass**

- [ ] **Step 6: Commit**

```bash
git add app/routers/status.py app/main.py tests/test_status.py
git commit -m "Add /status, /status/disk, and /status/gpu endpoints"
```

---

## Task 16 — Admin templates + dashboard

**Files:**
- Create: `app/templates/partials/nav.html`
- Create: `app/templates/admin/dashboard.html`
- Create: `app/routers/admin.py`
- Modify: `app/main.py`
- Create: `tests/test_admin_base.py`

- [ ] **Step 1: Tests**

```python
from app.auth import SESSION_COOKIE_NAME, hash_password, sign_session


async def _login(client, db):
    user_id = await db.create_user(
        username="admin", password_hash=hash_password("hunter22!")
    )
    token = sign_session(
        secret=client._transport.app.state.session_secret,
        user_id=user_id,
    )
    client.cookies.set(SESSION_COOKIE_NAME, token)
    return user_id


async def test_admin_requires_session(client, db):
    await db.create_user(
        username="admin", password_hash=hash_password("x" * 10)
    )
    resp = await client.get("/admin", follow_redirects=False)
    assert resp.status_code == 401


async def test_admin_dashboard_renders(client, db):
    await _login(client, db)
    resp = await client.get("/admin")
    assert resp.status_code == 200
    assert "Dashboard" in resp.text
    assert "Last inference" in resp.text
```

- [ ] **Step 2: Run — expect fail**

- [ ] **Step 3: Implement `app/routers/admin.py`**

```python
"""Admin UI routes (session-authenticated)."""
from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timezone

import httpx
from fastapi import APIRouter, Cookie, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from app.auth import (
    SESSION_COOKIE_NAME,
    generate_api_key, hash_api_key,
    issue_csrf_token, verify_csrf_token,
    verify_session_cookie,
)
from app.proxy import OLLAMA_BASE_URL

router = APIRouter(prefix="/admin")


async def _require_admin(request: Request, cookie: str | None):
    db = request.app.state.db
    if not await db.has_any_user():
        raise HTTPException(status_code=307, headers={"Location": "/setup"})
    secret = request.app.state.session_secret
    user = await verify_session_cookie(db=db, secret=secret, cookie=cookie)
    if user is None:
        raise HTTPException(status_code=401, detail="login required")
    return user


async def _check_csrf(request, user_id: int, token: str | None):
    if not token or not verify_csrf_token(
        secret=request.app.state.session_secret,
        user_id=user_id, token=token,
    ):
        raise HTTPException(status_code=400, detail="invalid csrf token")


@router.get("", response_class=HTMLResponse)
async def dashboard(
    request: Request,
    cori_session: str | None = Cookie(
        default=None, alias=SESSION_COOKIE_NAME
    ),
):
    user = await _require_admin(request, cori_session)
    db = request.app.state.db
    settings = await request.app.state.settings.resolved(db)

    last = await db.get_config_value("last_inference_at")
    shutdown_after_s = settings.shutdown_after_minutes * 60
    idle = 0
    shutdown_in = None
    if last:
        dt = datetime.fromisoformat(last.replace("Z", "+00:00"))
        idle = int((datetime.now(timezone.utc) - dt).total_seconds())
        if shutdown_after_s > 0:
            shutdown_in = max(shutdown_after_s - idle, 0)

    ollama_running = False
    try:
        async with httpx.AsyncClient(timeout=2) as c:
            r = await c.get(f"{OLLAMA_BASE_URL}/")
            ollama_running = r.status_code < 500
    except Exception:
        pass

    return request.app.state.templates.TemplateResponse(
        "admin/dashboard.html",
        {
            "request": request,
            "user": dict(user),
            "last_inference_at": last,
            "idle_seconds": idle,
            "shutdown_after_minutes": settings.shutdown_after_minutes,
            "shutdown_in_seconds": shutdown_in,
            "ollama_running": ollama_running,
            "runpod_configured": bool(
                settings.runpod_pod_id and settings.runpod_api_key
            ),
        },
    )
```

- [ ] **Step 4: Create `app/templates/partials/nav.html`**

```html
<nav>
  <a href="/admin">Dashboard</a>
  <a href="/admin/keys">API keys</a>
  <a href="/admin/models">Models</a>
  <a href="/admin/config">Config</a>
</nav>
```

- [ ] **Step 5: Create `app/templates/admin/dashboard.html`**

```html
{% extends "base.html" %}
{% block title %}Dashboard — CORI{% endblock %}
{% block body %}
{% include "partials/nav.html" %}
<main>
  <h1>Dashboard</h1>
  <table>
    <tr><th>Ollama</th>
        <td><span class="pill">{{ "running" if ollama_running else "down" }}</span></td></tr>
    <tr><th>Last inference</th><td>{{ last_inference_at or "never" }}</td></tr>
    <tr><th>Idle</th><td>{{ idle_seconds }} s</td></tr>
    <tr><th>Auto-shutdown</th>
        <td>
          {% if shutdown_after_minutes == 0 or not runpod_configured %}
            disabled
          {% else %}
            in {{ shutdown_in_seconds }} s
            (after {{ shutdown_after_minutes }} min idle)
          {% endif %}
        </td></tr>
  </table>
</main>
{% endblock %}
```

- [ ] **Step 6: Wire the router in `app/main.py`**

```python
    from app.routers import admin as admin_router
    app.include_router(admin_router.router)
```

- [ ] **Step 7: Run — expect pass**

- [ ] **Step 8: Commit**

```bash
git add app/routers/admin.py app/templates/partials/nav.html app/templates/admin/dashboard.html app/main.py tests/test_admin_base.py
git commit -m "Add admin dashboard with session auth"
```

---

## Task 17 — Admin: API-key management

**Files:**
- Modify: `app/routers/admin.py`
- Create: `app/templates/admin/keys.html`
- Create: `tests/test_admin_keys.py`

- [ ] **Step 1: Tests**

```python
import re

from app.auth import SESSION_COOKIE_NAME, hash_password, sign_session


async def _login(client, db):
    user_id = await db.create_user(
        username="admin", password_hash=hash_password("x" * 10)
    )
    client.cookies.set(
        SESSION_COOKIE_NAME,
        sign_session(
            secret=client._transport.app.state.session_secret,
            user_id=user_id,
        ),
    )
    return user_id


async def _fetch_csrf(client, url="/admin/keys"):
    resp = await client.get(url)
    m = re.search(
        r'name="csrf_token"[^>]*value="([^"]+)"', resp.text
    )
    assert m, "CSRF token field missing"
    return m.group(1)


async def test_keys_page_renders_empty(client, db):
    await _login(client, db)
    resp = await client.get("/admin/keys")
    assert resp.status_code == 200
    assert "No keys yet" in resp.text


async def test_generate_and_list_key(client, db):
    await _login(client, db)
    csrf = await _fetch_csrf(client)
    resp = await client.post(
        "/admin/keys",
        data={"name": "Chatsune prod", "csrf_token": csrf},
        follow_redirects=False,
    )
    assert resp.status_code == 200
    assert "cori_" in resp.text
    rows = await db.list_api_keys()
    assert len(rows) == 1 and rows[0]["name"] == "Chatsune prod"


async def test_delete_key(client, db):
    await _login(client, db)
    csrf = await _fetch_csrf(client)
    await client.post(
        "/admin/keys", data={"name": "tmp", "csrf_token": csrf}
    )
    key_id = (await db.list_api_keys())[0]["id"]
    csrf = await _fetch_csrf(client)
    resp = await client.post(
        f"/admin/keys/{key_id}/delete",
        data={"csrf_token": csrf},
        follow_redirects=False,
    )
    assert resp.status_code in (302, 303, 307)
    assert await db.list_api_keys() == []


async def test_generate_rejects_missing_csrf(client, db):
    await _login(client, db)
    resp = await client.post("/admin/keys", data={"name": "x"})
    assert resp.status_code == 400
```

- [ ] **Step 2: Run — expect fail**

- [ ] **Step 3: Implement key routes**

Append to `app/routers/admin.py`:

```python
@router.get("/keys", response_class=HTMLResponse)
async def keys_page(
    request: Request,
    cori_session: str | None = Cookie(
        default=None, alias=SESSION_COOKIE_NAME
    ),
):
    user = await _require_admin(request, cori_session)
    db = request.app.state.db
    csrf = issue_csrf_token(
        secret=request.app.state.session_secret, user_id=user["id"]
    )
    return request.app.state.templates.TemplateResponse(
        "admin/keys.html",
        {
            "request": request,
            "keys": [dict(r) for r in await db.list_api_keys()],
            "csrf_token": csrf,
            "fresh_key": None,
        },
    )


@router.post("/keys", response_class=HTMLResponse)
async def keys_create(
    request: Request,
    name: str = Form(...),
    csrf_token: str = Form(...),
    cori_session: str | None = Cookie(
        default=None, alias=SESSION_COOKIE_NAME
    ),
):
    user = await _require_admin(request, cori_session)
    await _check_csrf(request, user["id"], csrf_token)
    db = request.app.state.db
    key, prefix = generate_api_key()
    await db.create_api_key(
        name=name.strip() or "unnamed",
        key_hash=hash_api_key(key), key_prefix=prefix,
    )
    csrf = issue_csrf_token(
        secret=request.app.state.session_secret, user_id=user["id"]
    )
    return request.app.state.templates.TemplateResponse(
        "admin/keys.html",
        {
            "request": request,
            "keys": [dict(r) for r in await db.list_api_keys()],
            "csrf_token": csrf, "fresh_key": key,
        },
    )


@router.post("/keys/{key_id}/delete")
async def keys_delete(
    key_id: int,
    request: Request,
    csrf_token: str = Form(...),
    cori_session: str | None = Cookie(
        default=None, alias=SESSION_COOKIE_NAME
    ),
):
    user = await _require_admin(request, cori_session)
    await _check_csrf(request, user["id"], csrf_token)
    await request.app.state.db.delete_api_key(key_id)
    return RedirectResponse("/admin/keys", status_code=303)
```

- [ ] **Step 4: Create `app/templates/admin/keys.html`**

```html
{% extends "base.html" %}
{% block title %}API keys — CORI{% endblock %}
{% block body %}
{% include "partials/nav.html" %}
<main>
  <h1>API keys</h1>

  {% if fresh_key %}
  <section class="card">
    <h2>New key — copy it now</h2>
    <p>This is the only time the full key will ever be shown.</p>
    <p class="key-display">{{ fresh_key }}</p>
  </section>
  {% endif %}

  <section>
    <h2>Generate key</h2>
    <form method="post" action="/admin/keys">
      <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
      <label>Label
        <input name="name" placeholder="Chatsune prod" required></label>
      <button type="submit">Generate</button>
    </form>
  </section>

  <section>
    <h2>Existing keys</h2>
    {% if not keys %}
      <p>No keys yet.</p>
    {% else %}
    <table>
      <thead><tr><th>Name</th><th>Prefix</th><th>Created</th>
      <th>Last used</th><th></th></tr></thead>
      <tbody>
      {% for k in keys %}
        <tr>
          <td>{{ k.name }}</td>
          <td><code>{{ k.key_prefix }}</code></td>
          <td>{{ k.created_at }}</td>
          <td>{{ k.last_used_at or "never" }}</td>
          <td>
            <form method="post" action="/admin/keys/{{ k.id }}/delete"
                  onsubmit="return confirm('Delete this key?');">
              <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
              <button type="submit">Delete</button>
            </form>
          </td>
        </tr>
      {% endfor %}
      </tbody>
    </table>
    {% endif %}
  </section>
</main>
{% endblock %}
```

- [ ] **Step 5: Run — expect pass**

- [ ] **Step 6: Commit**

```bash
git add app/routers/admin.py app/templates/admin/keys.html tests/test_admin_keys.py
git commit -m "Add admin API-key management with CSRF protection"
```

---

## Task 18 — Admin: model management (list + delete + pull-polling)

**Files:**
- Modify: `app/routers/admin.py`
- Create: `app/templates/admin/models.html`
- Create: `tests/test_admin_models.py`

Pull-jobs live in an in-memory dict on `app.state.pull_jobs`.

- [ ] **Step 1: Tests**

```python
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
```

- [ ] **Step 2: Run — expect fail**

- [ ] **Step 3: Implement**

Append to `app/routers/admin.py`:

```python
@router.get("/models", response_class=HTMLResponse)
async def models_page(
    request: Request,
    cori_session: str | None = Cookie(
        default=None, alias=SESSION_COOKIE_NAME
    ),
):
    user = await _require_admin(request, cori_session)
    csrf = issue_csrf_token(
        secret=request.app.state.session_secret, user_id=user["id"]
    )
    tags = {"models": []}
    running = {"models": []}
    try:
        async with httpx.AsyncClient(timeout=10) as c:
            tr = await c.get(f"{OLLAMA_BASE_URL}/api/tags")
            if tr.status_code == 200:
                tags = tr.json()
            pr = await c.get(f"{OLLAMA_BASE_URL}/api/ps")
            if pr.status_code == 200:
                running = pr.json()
    except Exception:
        pass
    return request.app.state.templates.TemplateResponse(
        "admin/models.html",
        {
            "request": request,
            "models": tags.get("models", []),
            "running": running.get("models", []),
            "csrf_token": csrf,
        },
    )


def _pull_jobs(app):
    if not hasattr(app.state, "pull_jobs"):
        app.state.pull_jobs = {}
    return app.state.pull_jobs


async def _run_pull(app, job_id: str, name: str):
    jobs = _pull_jobs(app)
    jobs[job_id] = {"status": "running", "progress": None, "error": None}
    try:
        async with httpx.AsyncClient(timeout=None) as c:
            async with c.stream(
                "POST",
                f"{OLLAMA_BASE_URL}/api/pull",
                json={"name": name, "stream": True},
            ) as r:
                async for line in r.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    jobs[job_id]["progress"] = chunk
                    if chunk.get("status") == "success":
                        jobs[job_id]["status"] = "success"
                        return
    except Exception as exc:
        jobs[job_id]["status"] = "error"
        jobs[job_id]["error"] = str(exc)
        return
    jobs[job_id]["status"] = "success"


@router.post("/models/pull")
async def models_pull_start(
    request: Request,
    name: str = Form(...),
    csrf_token: str = Form(...),
    cori_session: str | None = Cookie(
        default=None, alias=SESSION_COOKIE_NAME
    ),
):
    user = await _require_admin(request, cori_session)
    await _check_csrf(request, user["id"], csrf_token)
    job_id = uuid.uuid4().hex
    asyncio.create_task(_run_pull(request.app, job_id, name))
    return {"job_id": job_id}


@router.get("/models/pull/{job_id}")
async def models_pull_status(
    job_id: str,
    request: Request,
    cori_session: str | None = Cookie(
        default=None, alias=SESSION_COOKIE_NAME
    ),
):
    await _require_admin(request, cori_session)
    job = _pull_jobs(request.app).get(job_id)
    if job is None:
        raise HTTPException(status_code=404)
    return job


@router.post("/models/{name:path}/delete")
async def models_delete(
    name: str,
    request: Request,
    csrf_token: str = Form(...),
    cori_session: str | None = Cookie(
        default=None, alias=SESSION_COOKIE_NAME
    ),
):
    user = await _require_admin(request, cori_session)
    await _check_csrf(request, user["id"], csrf_token)
    async with httpx.AsyncClient(timeout=30) as c:
        await c.request(
            "DELETE", f"{OLLAMA_BASE_URL}/api/delete",
            json={"name": name},
        )
    return RedirectResponse("/admin/models", status_code=303)
```

- [ ] **Step 4: Create `app/templates/admin/models.html`**

```html
{% extends "base.html" %}
{% block title %}Models — CORI{% endblock %}
{% block body %}
{% include "partials/nav.html" %}
<main>
  <h1>Models</h1>

  <section>
    <h2>Pull model</h2>
    <form id="pull-form">
      <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
      <label>Name <input name="name" placeholder="llama3" required></label>
      <button type="submit">Pull</button>
    </form>
    <pre id="pull-progress" hidden></pre>
  </section>

  <section>
    <h2>Installed</h2>
    {% if not models %}<p>No models installed.</p>{% else %}
    <table>
      <thead><tr><th>Name</th><th>Size</th><th>Modified</th><th></th></tr></thead>
      <tbody>
      {% for m in models %}
        <tr>
          <td>{{ m.name }}</td>
          <td>{{ "%.2f GB"|format((m.size or 0) / 1073741824) }}</td>
          <td>{{ m.modified_at }}</td>
          <td>
            <form method="post" action="/admin/models/{{ m.name }}/delete"
                  onsubmit="return confirm('Delete {{ m.name }}?');">
              <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
              <button>Delete</button>
            </form>
          </td>
        </tr>
      {% endfor %}
      </tbody>
    </table>
    {% endif %}
  </section>

  <section>
    <h2>Currently loaded</h2>
    {% if not running %}<p>Nothing loaded.</p>{% else %}
    <ul>{% for m in running %}<li>{{ m.name }}</li>{% endfor %}</ul>
    {% endif %}
  </section>
</main>

<script>
const form = document.getElementById('pull-form');
const out = document.getElementById('pull-progress');
form.addEventListener('submit', async (e) => {
  e.preventDefault();
  out.hidden = false;
  out.textContent = 'starting…';
  const fd = new FormData(form);
  const start = await fetch('/admin/models/pull', { method: 'POST', body: fd });
  const { job_id } = await start.json();
  while (true) {
    await new Promise(r => setTimeout(r, 2000));
    const r = await fetch('/admin/models/pull/' + job_id);
    if (!r.ok) { out.textContent = 'lost job'; break; }
    const j = await r.json();
    out.textContent = JSON.stringify(j, null, 2);
    if (j.status === 'success' || j.status === 'error') {
      if (j.status === 'success') setTimeout(() => location.reload(), 800);
      break;
    }
  }
});
</script>
{% endblock %}
```

- [ ] **Step 5: Run — expect pass**

- [ ] **Step 6: Commit**

```bash
git add app/routers/admin.py app/templates/admin/models.html tests/test_admin_models.py
git commit -m "Add admin model management with background pull and polling"
```

---

## Task 19 — Admin: config page

**Files:**
- Modify: `app/routers/admin.py`
- Create: `app/templates/admin/config.html`
- Create: `tests/test_admin_config.py`

- [ ] **Step 1: Tests**

```python
import re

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


async def _csrf(client):
    text = (await client.get("/admin/config")).text
    return re.search(
        r'name="csrf_token"[^>]*value="([^"]+)"', text
    ).group(1)


async def test_config_page_renders(client, db):
    await _login(client, db)
    resp = await client.get("/admin/config")
    assert resp.status_code == 200
    assert "shutdown_after_minutes" in resp.text


async def test_config_save_writes_db(client, db):
    await _login(client, db)
    csrf = await _csrf(client)
    resp = await client.post(
        "/admin/config",
        data={
            "csrf_token": csrf,
            "shutdown_after_minutes": "5",
            "runpod_pod_id": "pod-xyz",
            "runpod_api_key": "rk-secret",
        },
        follow_redirects=False,
    )
    assert resp.status_code in (302, 303, 307)
    assert await db.get_config_value("shutdown_after_minutes") == "5"
    assert await db.get_config_value("runpod_pod_id") == "pod-xyz"
    assert await db.get_config_value("runpod_api_key") == "rk-secret"


async def test_config_empty_clears_value(client, db):
    await _login(client, db)
    await db.set_config_value("runpod_pod_id", "old")
    csrf = await _csrf(client)
    await client.post(
        "/admin/config",
        data={
            "csrf_token": csrf,
            "shutdown_after_minutes": "15",
            "runpod_pod_id": "",
            "runpod_api_key": "",
        },
    )
    assert await db.get_config_value("runpod_pod_id") is None
```

- [ ] **Step 2: Run — expect fail**

- [ ] **Step 3: Implement**

Append to `app/routers/admin.py`:

```python
@router.get("/config", response_class=HTMLResponse)
async def config_page(
    request: Request,
    cori_session: str | None = Cookie(
        default=None, alias=SESSION_COOKIE_NAME
    ),
):
    user = await _require_admin(request, cori_session)
    db = request.app.state.db
    settings = await request.app.state.settings.resolved(db)
    csrf = issue_csrf_token(
        secret=request.app.state.session_secret, user_id=user["id"]
    )
    return request.app.state.templates.TemplateResponse(
        "admin/config.html",
        {"request": request, "settings": settings, "csrf_token": csrf},
    )


@router.post("/config")
async def config_save(
    request: Request,
    csrf_token: str = Form(...),
    shutdown_after_minutes: int = Form(...),
    runpod_pod_id: str = Form(""),
    runpod_api_key: str = Form(""),
    cori_session: str | None = Cookie(
        default=None, alias=SESSION_COOKIE_NAME
    ),
):
    user = await _require_admin(request, cori_session)
    await _check_csrf(request, user["id"], csrf_token)
    db = request.app.state.db
    await db.set_config_value(
        "shutdown_after_minutes", str(max(shutdown_after_minutes, 0))
    )
    for key, value in (
        ("runpod_pod_id", runpod_pod_id.strip()),
        ("runpod_api_key", runpod_api_key.strip()),
    ):
        if value:
            await db.set_config_value(key, value)
        else:
            await db.delete_config_value(key)
    return RedirectResponse("/admin/config", status_code=303)
```

- [ ] **Step 4: Create `app/templates/admin/config.html`**

```html
{% extends "base.html" %}
{% block title %}Config — CORI{% endblock %}
{% block body %}
{% include "partials/nav.html" %}
<main>
  <h1>Shutdown &amp; RunPod</h1>
  <form method="post" action="/admin/config">
    <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
    <label>Idle shutdown (minutes, 0 = disabled)
      <input type="number" name="shutdown_after_minutes" min="0"
             value="{{ settings.shutdown_after_minutes }}"></label>
    <label>RunPod Pod ID
      <input name="runpod_pod_id" value="{{ settings.runpod_pod_id or '' }}"></label>
    <label>RunPod API key
      <input type="password" name="runpod_api_key"
             value="{{ settings.runpod_api_key or '' }}"
             autocomplete="new-password"></label>
    <button type="submit">Save</button>
  </form>
</main>
{% endblock %}
```

- [ ] **Step 5: Run — expect pass**

- [ ] **Step 6: Commit**

```bash
git add app/routers/admin.py app/templates/admin/config.html tests/test_admin_config.py
git commit -m "Add admin config page for shutdown and RunPod settings"
```

---

## Task 20 — RunPod REST client

**Files:**
- Create: `app/runpod.py`
- Create: `tests/test_runpod.py`

- [ ] **Step 1: Tests**

```python
import pytest
import respx
from httpx import Response

from app.runpod import RUNPOD_BASE_URL, RunPodError, stop_pod


async def test_stop_pod_calls_expected_endpoint():
    with respx.mock(base_url=RUNPOD_BASE_URL) as mock:
        route = mock.post("/v1/pods/pod-abc/stop").mock(
            return_value=Response(200, json={"status": "stopped"})
        )
        await stop_pod(pod_id="pod-abc", api_key="rk-secret")
    assert route.called
    req = route.calls.last.request
    assert req.headers["authorization"] == "Bearer rk-secret"


async def test_stop_pod_raises_on_http_error():
    with respx.mock(base_url=RUNPOD_BASE_URL) as mock:
        mock.post("/v1/pods/bad/stop").mock(
            return_value=Response(401, json={"error": "unauthorised"})
        )
        with pytest.raises(RunPodError):
            await stop_pod(pod_id="bad", api_key="x")
```

- [ ] **Step 2: Run — expect ImportError**

- [ ] **Step 3: Implement**

`app/runpod.py`:

```python
"""Minimal RunPod REST client — we only need 'stop pod'."""
from __future__ import annotations

import httpx

RUNPOD_BASE_URL = "https://rest.runpod.io"


class RunPodError(RuntimeError):
    pass


async def stop_pod(*, pod_id: str, api_key: str) -> None:
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            f"{RUNPOD_BASE_URL}/v1/pods/{pod_id}/stop",
            headers={"Authorization": f"Bearer {api_key}"},
        )
    if resp.status_code >= 400:
        raise RunPodError(
            f"RunPod stop failed: {resp.status_code} {resp.text[:200]}"
        )
```

- [ ] **Step 4: Run — expect pass**

- [ ] **Step 5: Commit**

```bash
git add app/runpod.py tests/test_runpod.py
git commit -m "Add RunPod REST client for stop-pod calls"
```

---

## Task 21 — Watchdog background task

**Files:**
- Create: `app/watchdog.py`
- Modify: `app/main.py`
- Create: `tests/test_watchdog.py`

- [ ] **Step 1: Tests**

```python
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

from freezegun import freeze_time

from app.config import Settings
from app.watchdog import watchdog_tick


async def test_tick_skips_when_pod_id_missing(db):
    settings = Settings(
        shutdown_after_minutes=1, runpod_pod_id=None, runpod_api_key="k"
    )
    stop = AsyncMock()
    with patch("app.watchdog.stop_pod", stop):
        await watchdog_tick(db=db, settings=settings)
    stop.assert_not_awaited()


async def test_tick_skips_when_disabled(db):
    settings = Settings(
        shutdown_after_minutes=0,
        runpod_pod_id="p", runpod_api_key="k",
    )
    stop = AsyncMock()
    with patch("app.watchdog.stop_pod", stop):
        await watchdog_tick(db=db, settings=settings)
    stop.assert_not_awaited()


async def test_tick_skips_when_idle_below_threshold(db):
    with freeze_time("2026-04-14 12:00:00"):
        await db.set_config_value(
            "last_inference_at",
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
    settings = Settings(
        shutdown_after_minutes=10,
        runpod_pod_id="p", runpod_api_key="k",
    )
    stop = AsyncMock()
    with freeze_time("2026-04-14 12:05:00"):
        with patch("app.watchdog.stop_pod", stop):
            await watchdog_tick(db=db, settings=settings)
    stop.assert_not_awaited()


async def test_tick_stops_when_idle_exceeds_threshold(db):
    with freeze_time("2026-04-14 12:00:00"):
        await db.set_config_value(
            "last_inference_at",
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
    settings = Settings(
        shutdown_after_minutes=10,
        runpod_pod_id="pod-xyz",
        runpod_api_key="rk",
    )
    stop = AsyncMock()
    with freeze_time("2026-04-14 12:11:00"):
        with patch("app.watchdog.stop_pod", stop):
            await watchdog_tick(db=db, settings=settings)
    stop.assert_awaited_once_with(pod_id="pod-xyz", api_key="rk")


async def test_tick_handles_never_used_pod(db):
    settings = Settings(
        shutdown_after_minutes=1,
        runpod_pod_id="p", runpod_api_key="k",
    )
    stop = AsyncMock()
    with patch("app.watchdog.stop_pod", stop):
        await watchdog_tick(db=db, settings=settings)
    stop.assert_not_awaited()
```

- [ ] **Step 2: Run — expect ImportError**

- [ ] **Step 3: Implement**

`app/watchdog.py`:

```python
"""Idle-shutdown background task."""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone

from app.config import Settings
from app.runpod import RunPodError, stop_pod

log = logging.getLogger("cori.watchdog")


async def watchdog_tick(*, db, settings: Settings) -> None:
    resolved = await settings.resolved(db)

    if not (resolved.runpod_pod_id and resolved.runpod_api_key):
        return
    if resolved.shutdown_after_minutes <= 0:
        return

    last = await db.get_config_value("last_inference_at")
    if last is None:
        return

    last_dt = datetime.fromisoformat(last.replace("Z", "+00:00"))
    idle_min = (datetime.now(timezone.utc) - last_dt).total_seconds() / 60
    if idle_min < resolved.shutdown_after_minutes:
        return

    log.warning(
        "Idle for %.1f min >= %s min — stopping RunPod pod %s",
        idle_min,
        resolved.shutdown_after_minutes,
        resolved.runpod_pod_id,
    )
    try:
        await stop_pod(
            pod_id=resolved.runpod_pod_id,
            api_key=resolved.runpod_api_key,
        )
        await db.set_config_value(
            "stopped_at",
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
    except RunPodError as exc:
        log.error("RunPod stop failed: %s", exc)


async def watchdog_loop(
    *, db, settings: Settings, interval_seconds: int = 60
) -> None:
    while True:
        try:
            await watchdog_tick(db=db, settings=settings)
        except Exception:
            log.exception("watchdog_tick raised")
        await asyncio.sleep(interval_seconds)
```

- [ ] **Step 4: Run — expect pass**

- [ ] **Step 5: Start the loop from the lifespan**

In `app/main.py` update `lifespan`:

```python
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owned_db = db is None
        if owned_db:
            app.state.db = Database(settings.db_path)
            await app.state.db.connect()
        else:
            app.state.db = db
        app.state.settings = settings
        app.state.session_secret = await get_or_create_session_secret(
            app.state.db
        )
        app.state.templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

        from app.watchdog import watchdog_loop
        watchdog_task = asyncio.create_task(
            watchdog_loop(db=app.state.db, settings=settings)
        )
        try:
            yield
        finally:
            watchdog_task.cancel()
            try:
                await watchdog_task
            except (asyncio.CancelledError, Exception):
                pass
            if owned_db:
                await app.state.db.close()
```

- [ ] **Step 6: Run full test suite — confirm no regressions**

Run: `uv run pytest -q`

- [ ] **Step 7: Commit**

```bash
git add app/watchdog.py app/main.py tests/test_watchdog.py
git commit -m "Add watchdog background task with RunPod stop on idle"
```

---

## Task 22 — s6-overlay services

**Files:**
- Create: `s6-overlay/s6-rc.d/user/contents.d/ollama` (empty marker)
- Create: `s6-overlay/s6-rc.d/user/contents.d/fastapi` (empty marker)
- Create: `s6-overlay/s6-rc.d/ollama/type`
- Create: `s6-overlay/s6-rc.d/ollama/run`
- Create: `s6-overlay/s6-rc.d/fastapi/type`
- Create: `s6-overlay/s6-rc.d/fastapi/dependencies.d/ollama` (empty marker)
- Create: `s6-overlay/s6-rc.d/fastapi/run`

- [ ] **Step 1: Create directory skeleton**

```bash
mkdir -p s6-overlay/s6-rc.d/user/contents.d
mkdir -p s6-overlay/s6-rc.d/ollama
mkdir -p s6-overlay/s6-rc.d/fastapi/dependencies.d
```

- [ ] **Step 2: Mark both services as user-bundle members**

```bash
touch s6-overlay/s6-rc.d/user/contents.d/ollama
touch s6-overlay/s6-rc.d/user/contents.d/fastapi
```

- [ ] **Step 3: Define `ollama` longrun**

`s6-overlay/s6-rc.d/ollama/type`:

```
longrun
```

`s6-overlay/s6-rc.d/ollama/run`:

```
#!/command/execlineb -P
with-contenv
fdmove -c 2 1
foreground { echo "[ollama] starting" }
ollama serve
```

- [ ] **Step 4: Define `fastapi` longrun**

`s6-overlay/s6-rc.d/fastapi/type`:

```
longrun
```

`s6-overlay/s6-rc.d/fastapi/dependencies.d/ollama` — empty file.

`s6-overlay/s6-rc.d/fastapi/run`:

```
#!/command/execlineb -P
with-contenv
fdmove -c 2 1
foreground { echo "[fastapi] starting" }
cd /app
uv run uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips *
```

- [ ] **Step 5: Make the `run` scripts executable**

```bash
chmod +x s6-overlay/s6-rc.d/ollama/run s6-overlay/s6-rc.d/fastapi/run
```

- [ ] **Step 6: Commit**

```bash
git add s6-overlay
git commit -m "Add s6-overlay service definitions for ollama and fastapi"
```

---

## Task 23 — Dockerfile

**Files:**
- Create: `Dockerfile`

- [ ] **Step 1: Create `Dockerfile`**

```dockerfile
FROM ollama/ollama:latest

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3.12 python3.12-venv python3.12-dev \
      build-essential curl xz-utils ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ARG S6_OVERLAY_VERSION=3.1.6.2
ADD https://github.com/just-containers/s6-overlay/releases/download/v${S6_OVERLAY_VERSION}/s6-overlay-noarch.tar.xz /tmp/s6n.tar.xz
ADD https://github.com/just-containers/s6-overlay/releases/download/v${S6_OVERLAY_VERSION}/s6-overlay-x86_64.tar.xz /tmp/s6x.tar.xz
RUN tar -C / -Jxpf /tmp/s6n.tar.xz \
 && tar -C / -Jxpf /tmp/s6x.tar.xz \
 && rm -f /tmp/s6n.tar.xz /tmp/s6x.tar.xz

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY app/ ./app/
COPY s6-overlay/ /etc/s6-overlay/

ENV OLLAMA_MODELS=/workspace/ollama \
    OLLAMA_HOST=127.0.0.1:11434 \
    DB_PATH=/workspace/db/core.db \
    PORT=8000 \
    S6_KEEP_ENV=1 \
    S6_SERVICES_GRACETIME=5000

EXPOSE 8000

ENTRYPOINT ["/init"]
CMD []
```

- [ ] **Step 2: Local build check**

Run: `docker build -t cori:local .`
Expected: image builds successfully.

- [ ] **Step 3: Commit**

```bash
git add Dockerfile
git commit -m "Add Dockerfile based on ollama/ollama with s6-overlay and uv"
```

---

## Task 24 — GitHub Actions workflow

**Files:**
- Create: `.github/workflows/docker.yml`

Mirrors the `chatsune` repository's `docker.yml` pattern, adapted for a single image.

- [ ] **Step 1: Create the workflow**

```yaml
name: Docker Build & Push

on:
  push:
    branches: [master]
    tags: ["v*.*.*"]
  pull_request:
    branches: [master]

env:
  REGISTRY: ghcr.io
  IMAGE: ghcr.io/symphonic-navigator/chatsune-ollama-runpod-integration-cuda

jobs:
  build:
    name: Build Image
    runs-on: ubuntu-latest
    permissions:
      contents: read
      packages: write
      id-token: write
    outputs:
      tags: ${{ steps.meta.outputs.tags }}
      digest: ${{ steps.build-and-push.outputs.digest }}

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Install cosign
        if: github.event_name != 'pull_request'
        uses: sigstore/cosign-installer@v3

      - name: Set up Docker Buildx
        uses: docker/setup-buildx-action@v3

      - name: Log into registry
        if: github.event_name != 'pull_request'
        uses: docker/login-action@v3
        with:
          registry: ${{ env.REGISTRY }}
          username: ${{ github.actor }}
          password: ${{ secrets.GITHUB_TOKEN }}

      - name: Extract Docker metadata
        id: meta
        uses: docker/metadata-action@v5
        with:
          images: ${{ env.IMAGE }}
          tags: |
            type=ref,event=branch
            type=ref,event=pr
            type=semver,pattern={{version}}
            type=semver,pattern={{major}}.{{minor}}
            type=semver,pattern={{major}}
            type=sha
            type=raw,value=latest,enable={{is_default_branch}}

      - name: Build and push Docker image
        id: build-and-push
        uses: docker/build-push-action@v6
        with:
          context: .
          push: ${{ github.event_name != 'pull_request' }}
          tags: ${{ steps.meta.outputs.tags }}
          labels: ${{ steps.meta.outputs.labels }}
          cache-from: type=gha,scope=cori
          cache-to: type=gha,mode=max,scope=cori

      - name: Sign the published Docker image
        if: github.event_name != 'pull_request'
        env:
          TAGS: ${{ steps.meta.outputs.tags }}
          DIGEST: ${{ steps.build-and-push.outputs.digest }}
        run: echo "${TAGS}" | xargs -I {} cosign sign --yes {}@${DIGEST}

      - name: Write build manifest
        env:
          TRIGGER: ${{ github.event_name }}
        run: |
          SHORT_SHA=$(echo "$GITHUB_SHA" | cut -c1-7)
          cat > build-manifest.json << 'MANIFEST_EOF'
          {
            "schema": "cori-build/v1",
            "artifact": "chatsune-ollama-runpod-integration-cuda"
          }
          MANIFEST_EOF
          # Fill dynamic values via jq to avoid nested heredoc quoting issues.
          TMP=$(mktemp)
          jq \
            --arg built_at "$(date -u +"%Y-%m-%dT%H:%M:%SZ")" \
            --arg trigger "$TRIGGER" \
            --arg sha "$SHORT_SHA" \
            --arg ref "${{ env.IMAGE }}:sha-$SHORT_SHA" \
            '. + {
              built_at: $built_at,
              trigger: $trigger,
              artifacts: [{
                name: "cori",
                type: "docker",
                version: $sha,
                ref: $ref
              }]
            }' build-manifest.json > "$TMP" && mv "$TMP" build-manifest.json

      - name: Upload build manifest
        uses: actions/upload-artifact@v4
        with:
          name: build-manifest
          path: build-manifest.json
          retention-days: 7

  report:
    name: Build Report
    runs-on: ubuntu-latest
    needs: [build]
    if: always()
    steps:
      - name: Summarise built image
        run: |
          echo "## Docker Build Report" >> $GITHUB_STEP_SUMMARY
          echo "" >> $GITHUB_STEP_SUMMARY
          echo "| Image | Tags |" >> $GITHUB_STEP_SUMMARY
          echo "|-------|------|" >> $GITHUB_STEP_SUMMARY
          TAGS="${{ needs.build.outputs.tags }}"
          if [ -n "$TAGS" ]; then
            FORMATTED="${TAGS//$'\n'/<br>}"
            FORMATTED="${FORMATTED%<br>}"
            echo "| cori | $FORMATTED |" >> $GITHUB_STEP_SUMMARY
          else
            echo "| cori | _(not pushed — PR or failed)_ |" >> $GITHUB_STEP_SUMMARY
          fi
          echo "" >> $GITHUB_STEP_SUMMARY
          echo "Build job: ${{ needs.build.result }}" >> $GITHUB_STEP_SUMMARY
```

- [ ] **Step 2: Commit**

```bash
git add .github/workflows/docker.yml
git commit -m "Add GitHub Actions workflow to build and push Docker image"
```

---

## Task 25 — `.env.example` and README

**Files:**
- Create: `.env.example`
- Create: `README.md`

- [ ] **Step 1: Create `.env.example`**

```ini
# CORI — Chatsune Ollama RunPod Integration
# Copy this file to `.env` and edit the values you need.
# All of these are optional — unset values fall back to the defaults shown.

OLLAMA_MODELS=/workspace/ollama
DB_PATH=/workspace/db/core.db
PORT=8000

# --- Auto-shutdown (optional; also configurable in the admin UI) ------------
SHUTDOWN_AFTER_MINUTES=15
# RUNPOD_POD_ID=pod-xxxxxxxx
# RUNPOD_API_KEY=rpa_...
```

- [ ] **Step 2: Create `README.md`**

```markdown
# CORI — Chatsune Ollama RunPod Integration

A self-configuring Docker image that runs Ollama on a RunPod GPU pod behind
an authenticated FastAPI gateway. It exposes the full Ollama `/api/*`
surface over a single HTTPS endpoint (TLS terminates at the RunPod edge
proxy), adds a minimal admin UI for API-key and model management, and
automatically stops the pod after a configurable idle period so you do not
pay for a GPU overnight.

Image: `ghcr.io/symphonic-navigator/chatsune-ollama-runpod-integration-cuda:latest`

## Why

RunPod GPU pods are billed by the hour. Leaving one running overnight is
expensive. CORI keeps the convenience of a permanent HTTPS endpoint while
cutting the bill when nobody is using it.

## What it does

- Wraps Ollama (`127.0.0.1:11434`, not exposed) with a FastAPI gateway on
  port 8000.
- Requires a Bearer API key for every `/api/*` request, with SHA-256-hashed
  key storage and a single admin account protected by an argon2id password.
- Streams `/api/chat`, `/api/generate`, and `/api/embeddings` responses
  through without buffering.
- Provides an admin UI at `/admin` for generating API keys, pulling and
  deleting models, and configuring auto-shutdown.
- Runs a background watchdog that calls RunPod REST
  `POST /v1/pods/{id}/stop` after the pod has been idle for longer than
  the configured threshold.

Only Ollama's native `/api/*` surface is proxied. OpenAI-compat `/v1/*`
endpoints are out of scope.

## Deployment (RunPod)

1. **Create a Network Volume** at least 50 GB in size.
2. **Create a GPU pod** and attach the volume at `/workspace`.
3. **Custom Docker image**:
   `ghcr.io/symphonic-navigator/chatsune-ollama-runpod-integration-cuda:latest`
4. **Expose HTTP port 8000** through the RunPod proxy. Do not expose 11434.
5. **Environment variables** — see the table below. None are strictly
   required; you can set everything from the admin UI after first login.
6. **Start the pod**. RunPod gives you an HTTPS URL of the form
   `https://<pod-id>-8000.proxy.runpod.net`.
7. **Open the URL** — you will be redirected to `/setup`.

## Environment variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `OLLAMA_MODELS` | no | `/workspace/ollama` | Model storage directory. |
| `DB_PATH` | no | `/workspace/db/core.db` | SQLite database location. |
| `PORT` | no | `8000` | FastAPI listen port. |
| `SHUTDOWN_AFTER_MINUTES` | no | `15` | Idle minutes before auto-stop. `0` disables the watchdog. |
| `RUNPOD_POD_ID` | no | — | Pod ID used by the watchdog. Also settable in the UI. |
| `RUNPOD_API_KEY` | no | — | RunPod API key used by the watchdog. Also settable in the UI. |

Values saved in the admin UI override environment variables.

## First login

1. Open `https://<pod-id>-8000.proxy.runpod.net/`.
2. Create the admin user (password ≥ 8 chars).
3. Go to **API keys** → **Generate** → copy the `cori_…` key (shown once).
4. Go to **Models** → **Pull** a model of your choice.
5. Go to **Config** to adjust the idle timeout or enter RunPod credentials.

## Pointing Chatsune at CORI

In Chatsune's Ollama adapter, choose the new **via CORI** option and
provide:

- Endpoint: `https://<pod-id>-8000.proxy.runpod.net`
- API key: the `cori_…` key from the admin UI

The adapter sends `Authorization: Bearer <key>` on every request.

## Auto-shutdown

When `SHUTDOWN_AFTER_MINUTES > 0` and both `RUNPOD_POD_ID` and
`RUNPOD_API_KEY` are set, a background task checks every 60 seconds
whether the last inference is older than the configured threshold. If so,
it calls `POST https://rest.runpod.io/v1/pods/{id}/stop`. This releases
the GPU and halts billing within seconds while preserving the pod
definition and its attached storage — you can resume the pod later from
the RunPod console and CORI picks up where it left off.

A future iteration may add `terminate` (which deletes the pod) as an
option.

To disable auto-shutdown, set `shutdown_after_minutes` to `0` in the
admin UI.

## Security model

- All `/api/*` traffic requires a Bearer API key (SHA-256-hashed in DB).
- Admin password: argon2id.
- Session cookies: `Secure`, `HttpOnly`, `SameSite=Strict`, signed with a
  per-install session secret auto-generated on first start.
- Admin forms use HMAC-signed CSRF tokens (1-hour lifetime).
- TLS is terminated by the RunPod edge proxy. Uvicorn runs with
  `--proxy-headers --forwarded-allow-ips='*'`.

## Lost admin account

There is no password recovery. Delete `/workspace/db/core.db` and restart
the pod — your models (under `/workspace/ollama`) are unaffected.

## Licence

GPL-3.0-or-later. See `LICENCE`.
```

- [ ] **Step 3: Commit**

```bash
git add .env.example README.md
git commit -m "Add .env.example and README with deployment instructions"
```

---

## Final verification

- [ ] **Step 1: Run the full test suite**

Run: `uv run pytest -q`
Expected: everything green.

- [ ] **Step 2: Build the image locally**

Run: `docker build -t cori:local .`
Expected: image builds.

- [ ] **Step 3: Smoke-run the image**

Run:

```bash
docker run --rm -p 8000:8000 -v "$(pwd)/workspace:/workspace" cori:local
```

Open `http://localhost:8000/healthz` → `{"status":"ok"}`.
Open `http://localhost:8000/` → redirect to `/setup`.

(On machines without a GPU, Ollama inference will fail, but everything
else works — graceful-degradation decisions hold.)

- [ ] **Step 4: Push the branch and let CI run**

```bash
git push origin master
```

Expected: GitHub Actions builds, pushes, signs the image; build manifest
is uploaded as a workflow artefact.

---

## Spec-coverage self-review

Checked against CLAUDE.md:

- What we are building, architecture, s6 process manager — tasks 10, 22, 23.
- TLS termination at RunPod proxy, `Secure`/`SameSite=Strict` cookies,
  uvicorn `--proxy-headers --forwarded-allow-ips='*'` — tasks 11, 22.
- Tech stack: aiosqlite (raw), argon2-cffi, itsdangerous, httpx, Jinja2
  — tasks 1–11.
- Volume layout with auto-created `/workspace/db` — task 2.
- Env vars + DB precedence; internal `OLLAMA_HOST` and `session_secret`
  — tasks 4, 6, 23, 25.
- DB schema (users, api_keys, config) with argon2id and `session_secret`
  — tasks 2, 3, 6.
- First-run flow; `/setup` returns 404 after a user exists — task 11.
- Admin dashboard, keys, models (pulls via polling), config — tasks
  16–19.
- `/status`, `/status/disk`, `/status/gpu` (graceful degradation) — tasks
  14, 15.
- Ollama proxy: streaming, `last_inference_at` updated at start + end,
  `/v1/*` not proxied — tasks 12, 13.
- Watchdog background task; RunPod REST `/stop` (not `/terminate`) —
  tasks 20, 21.
- s6-overlay services, Dockerfile, GitHub Actions with cosign signing and
  build manifest, `.env.example`, README — tasks 22–25.
- GPL-3.0 licence: added manually by Chris — noted in README (task 25)
  and file structure.

No gaps identified.
