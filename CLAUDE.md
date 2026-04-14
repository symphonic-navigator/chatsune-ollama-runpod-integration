# Chatsune Ollama RunPod Integration — Claude Code Briefing

> This document is the authoritative project brief for Claude Code.
> Read it fully before writing any code or creating any files.

---

## What We Are Building

A **single Docker image** that turns a RunPod GPU pod into a fully managed,
self-securing Ollama inference backend. It is designed to be deployed without
any manual configuration — only a `.env` file at launch time.

The image will be published as:

```
ghcr.io/symphonic-navigator/chatsune-ollama-runpod-integration-cuda:latest
```

---

## Why It Exists

RunPod GPU pods are billed by the hour. Leaving one running overnight is
expensive. This project solves that by:

1. Wrapping Ollama with a **proper authenticated API gateway** (FastAPI)
2. Providing an **admin UI** for model and key management
3. **Auto-stopping** the pod via the RunPod REST API after a configurable
   idle period (default: 15 minutes of no inference activity). `stop` is used
   rather than `terminate` — the pod stays defined (and its storage is
   preserved), but the GPU is released so billing halts. A later iteration
   may add `terminate` as an option.

Target user: Chris, running Chatsune locally or in the cloud, pointing it at
this endpoint for remote GPU inference when the local Strix Halo isn't enough.

---

## Architecture

```
Client (HTTPS)
    │
    ▼
RunPod HTTP proxy (TLS terminates here — *.proxy.runpod.net / Cloudflare)
    │
    ▼
FastAPI (port 8000, plain HTTP, binds 0.0.0.0)
    ├── /setup            → First-run admin creation (no auth)
    ├── /admin/*          → Admin UI (session cookie)
    ├── /status/*         → System info (Bearer token OR admin session)
    └── /api/*            → Ollama proxy (Bearer token required)
    │
    ▼
Ollama (port 11434, bound to 127.0.0.1 only — not exposed)
```

Process manager: **s6-overlay**
Services: `ollama`, `fastapi` (uvicorn)
No nginx. FastAPI handles everything.

**TLS**: terminated by the RunPod HTTP proxy. The container serves plain HTTP
on port 8000. Uvicorn is started with `--proxy-headers
--forwarded-allow-ips='*'` so it trusts `X-Forwarded-Proto`, and session
cookies are set with `Secure` + `SameSite=Strict`. Never force an
HTTP→HTTPS redirect inside the container (would cause redirect loops through
the proxy).

---

## Technology Stack

| Layer | Choice | Reason |
|---|---|---|
| Container base | `ollama/ollama:latest` (CUDA) | Ollama + GPU drivers included |
| Process manager | s6-overlay v3 | Clean multi-process in Docker |
| Gateway | Python 3.12 + FastAPI + uvicorn | Lightweight, async, familiar |
| Templates | Jinja2 (bundled with FastAPI) | No build step for frontend |
| Database | SQLite via `aiosqlite` (raw, no ORM / no `databases` lib) | Zero-dependency, file-based |
| HTTP client | `httpx` (async) | For proxying to Ollama + RunPod REST calls |
| Password hashing | `argon2-cffi` | Current OWASP recommendation |
| Auth | Session cookies (admin UI) + Bearer tokens (API) | Simple and correct |
| CSRF | HMAC-signed anti-CSRF token on admin forms | No claims needed, just "authorised now" |

Python dependency management: **uv**

---

## Volume Layout

RunPod pods should mount `/workspace` as persistent network storage.

```
/workspace/
├── db/
│   └── core.db          ← SQLite database
└── ollama/              ← Ollama model storage

Environment variable for Ollama: OLLAMA_MODELS=/workspace/ollama
```

If `/workspace` is not mounted, the container falls back to local paths
(acceptable for ephemeral testing, not for production use).

---

## Environment Variables

All configuration is via environment variables. No config files required.

| Variable | Required | Default | Description |
|---|---|---|---|
| `OLLAMA_MODELS` | No | `/workspace/ollama` | Ollama model directory |
| `DB_PATH` | No | `/workspace/db/core.db` | SQLite database path |
| `PORT` | No | `8000` | FastAPI listen port |
| `RUNPOD_POD_ID` | No* | — | Pod ID for self-termination |
| `RUNPOD_API_KEY` | No* | — | RunPod API key for self-termination |
| `SHUTDOWN_AFTER_MINUTES` | No | `15` | Default idle timeout |

*These can also be set via the admin UI after first login. If not set as env
vars, the auto-shutdown feature is disabled until configured through the UI.

**Precedence**: values persisted in the SQLite `config` table **override**
environment variables for any key that appears in both. Env vars act only as
first-run defaults — once the admin has saved a value in the UI, the DB wins
forever (until changed again in the UI). This keeps runtime configuration
changes sticky across pod restarts without having to edit RunPod env vars.

**Not exposed as env vars** (managed internally):

- `OLLAMA_HOST=127.0.0.1:11434` — forces Ollama to bind loopback only, so the
  image cannot accidentally serve unauthenticated inference even if port
  11434 were exposed. Set in the Dockerfile.
- `SESSION_SECRET` — auto-generated (32 random bytes, URL-safe) on first
  start and persisted in the `config` table. Never read from env.

---

## Database Schema (SQLite)

### `users`

```sql
CREATE TABLE users (
    id INTEGER PRIMARY KEY,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,         -- argon2id (via argon2-cffi)
    is_admin INTEGER NOT NULL DEFAULT 1, -- only one user (admin)
    created_at TEXT NOT NULL
);
```

### `api_keys`

```sql
CREATE TABLE api_keys (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,                  -- human label, e.g. "Chatsune prod"
    key_hash TEXT NOT NULL,              -- SHA-256 of the actual key
    key_prefix TEXT NOT NULL,            -- first 8 chars, shown in UI
    created_at TEXT NOT NULL,
    last_used_at TEXT
);
```

### `config`

```sql
CREATE TABLE config (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
-- Keys: shutdown_after_minutes, runpod_pod_id, runpod_api_key,
--       last_inference_at, session_secret
```

---

## First-Run Flow

1. Container starts. FastAPI checks: does `users` table have any rows?
2. **No rows** → all requests to non-`/setup` routes redirect to `/setup`
3. `/setup` renders a simple form: choose admin username + password
4. On submit: user is created, session cookie is set, redirect to `/admin`
5. **From this point on**, `/setup` is permanently disabled (returns 404)

There is no password recovery. If the admin account is lost, delete the SQLite
database and restart (models are unaffected, they live in `/workspace/ollama`).

---

## Admin UI — Routes & Features

All `/admin/*` routes require a valid session cookie.

### `GET /admin` — Dashboard

- Last inference timestamp
- Time remaining until auto-shutdown (or "disabled" if not configured)
- Ollama status (is it running?)
- Quick links to sub-pages

### `GET /admin/keys` — API Key Management

- List all keys (name, prefix, created_at, last_used_at)
- Button: Generate new key (POST /admin/keys)
  - Shows the full key **once** in a modal — never stored in plaintext
- Button: Delete key (DELETE /admin/keys/{id})

### `GET /admin/models` — Model Management

- Calls Ollama `/api/tags` → renders model list (name, size, modified_at)
- Button: Pull model → calls Ollama `/api/pull` (stream progress to UI)
- Button: Delete model → calls Ollama `/api/delete`
- Shows: `GET /api/ps` output (currently running/loaded models)

### `GET /admin/config` — Shutdown & RunPod Config

- Form fields:
  - `shutdown_after_minutes` (integer, 0 = disabled)
  - `runpod_pod_id` (text)
  - `runpod_api_key` (password field)
- Current idle time shown live (JS polling `/status/inference`)
- Save button → POST /admin/config

---

## Status Endpoints

Auth: **Bearer token required** for external callers (Chatsune, monitoring).
An active admin session cookie is also accepted so the dashboard can use the
same endpoints without a separate key. There is no "LAN / unauthenticated"
path — the pod is always reached through the public RunPod proxy.

### `GET /status`

```json
{
  "ollama": "running",
  "last_inference_at": "2025-04-14T18:32:00Z",
  "idle_seconds": 420,
  "shutdown_after_seconds": 900,
  "shutdown_in_seconds": 480,
  "uptime_seconds": 3600
}
```

### `GET /status/disk`

```json
{
  "workspace": {
    "total_gb": 50.0,
    "used_gb": 12.4,
    "free_gb": 37.6,
    "percent_used": 24.8
  }
}
```

### `GET /status/gpu`

Raw output of `nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits` parsed into JSON.

**Graceful degradation**: if `nvidia-smi` is not available (development on
the Strix Halo, non-CUDA base image, etc.) or exits non-zero, the endpoint
returns HTTP 200 with `{"gpu": "unavailable"}` rather than 5xx. The rest of
the image (proxy, admin UI, watchdog) must remain fully testable on dev
machines without a GPU.

---

## Ollama Proxy — `/api/*`

All requests to `/api/*` are:

1. Checked for a valid `Authorization: Bearer <key>` header
2. If valid: forwarded verbatim to `http://127.0.0.1:11434/api/*`
3. Response streamed back as-is (preserving chunked encoding for `/api/chat`,
   `/api/generate`, etc.)
4. `last_inference_at` in the `config` table is updated **twice** for every
   inference request (`/api/chat`, `/api/generate`, `/api/embeddings`):
   - once **at request start** (so a long-running stream is never treated
     as idle while it is in flight)
   - once **at stream completion or error** (so aborted/failed streams also
     refresh the idle timer)

The proxy must be **fully Ollama API compatible** — Chatsune must be able to
point directly at the RunPod-proxied HTTPS URL with no changes. Only the
Ollama-native `/api/*` namespace is proxied; the OpenAI-compat `/v1/*`
namespace is **not** exposed (out of scope — this image targets Ollama
clients only).

Custom endpoints (`/status/*`, `/admin/*`, `/setup`) live outside the
`/api/*` namespace and therefore cannot collide with Ollama.

---

## Watchdog (Auto-Shutdown)

Implemented as a FastAPI background task (`asyncio`), not a separate process.

```python
# Pseudocode — runs every 60 seconds
async def watchdog_loop():
    while True:
        await asyncio.sleep(60)
        config = await get_config()
        if not config.runpod_pod_id or not config.runpod_api_key:
            continue  # not configured, skip
        if config.shutdown_after_minutes == 0:
            continue  # disabled
        last = config.last_inference_at
        idle = (now() - last).total_seconds() / 60
        if idle >= config.shutdown_after_minutes:
            await stop_pod(config.runpod_pod_id, config.runpod_api_key)
```

### RunPod Stop API Call

We use the REST endpoint (not the older GraphQL API):

```http
POST https://rest.runpod.io/v1/pods/{pod_id}/stop
Authorization: Bearer {RUNPOD_API_KEY}
```

`stop` releases the GPU and halts billing within seconds while preserving
the pod definition and its attached storage. A later iteration may expose
`terminate` (which deletes the pod entirely) as an alternative — out of
scope for the first version.

After sending the stop request, log the event. The FastAPI process does
not need to exit; s6-overlay will be torn down by RunPod as the pod stops.

---

## Project File Structure

```
chatsune-ollama-runpod-integration/
├── CLAUDE.md                        ← This file
├── README.md                        ← User-facing documentation
├── LICENCE                          ← GPL-3.0 (added manually)
├── Dockerfile
├── .env.example
├── .gitignore
├── pyproject.toml                   ← uv project file
├── uv.lock
│
├── .github/
│   └── workflows/
│       └── docker.yml               ← Build & push to ghcr.io, cosign sign
│
├── app/
│   ├── main.py                      ← FastAPI app, lifespan, router includes
│   ├── config.py                    ← Settings (env vars, defaults)
│   ├── database.py                  ← SQLite init, migrations, helpers
│   ├── auth.py                      ← Session handling, API key verification
│   ├── watchdog.py                  ← Idle detection + RunPod shutdown
│   ├── proxy.py                     ← Ollama reverse proxy logic
│   │
│   ├── routers/
│   │   ├── setup.py                 ← /setup (first-run only)
│   │   ├── admin.py                 ← /admin/* (UI routes)
│   │   ├── status.py                ← /status/* (JSON endpoints)
│   │   └── api.py                   ← /api/* (Ollama proxy)
│   │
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
│
└── s6-overlay/
    ├── s6-rc.d/
    │   ├── ollama/
    │   │   ├── type                 ← "longrun"
    │   │   └── run                  ← ollama serve
    │   └── fastapi/
    │       ├── type                 ← "longrun"
    │       ├── dependencies/        ← depends on ollama
    │       └── run                  ← uvicorn app.main:app
    └── fix-attrs.d/
        └── workspace.conf           ← ensure /workspace/db exists
```

---

## Dockerfile Outline

```dockerfile
FROM ollama/ollama:latest

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv curl xz-utils \
    && rm -rf /var/lib/apt/lists/*

# uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# s6-overlay
ARG S6_OVERLAY_VERSION=3.1.6.2
ADD https://github.com/just-containers/s6-overlay/releases/download/v${S6_OVERLAY_VERSION}/s6-overlay-noarch.tar.xz /tmp/
ADD https://github.com/just-containers/s6-overlay/releases/download/v${S6_OVERLAY_VERSION}/s6-overlay-x86_64.tar.xz /tmp/
RUN tar -C / -Jxpf /tmp/s6-overlay-noarch.tar.xz \
    && tar -C / -Jxpf /tmp/s6-overlay-x86_64.tar.xz

# Python app
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY app/ ./app/
COPY s6-overlay/ /etc/s6-overlay/

ENV OLLAMA_MODELS=/workspace/ollama
ENV OLLAMA_HOST=127.0.0.1:11434
ENV DB_PATH=/workspace/db/core.db
ENV PORT=8000

EXPOSE 8000

ENTRYPOINT ["/init"]
```

---

## Implementation Order for Claude Code

Work in this order. Complete and test each step before moving on.

1. **Project scaffold** — `pyproject.toml`, directory structure, empty modules
2. **Database** — `database.py`: schema creation, migration helper, CRUD for
   all three tables (raw `aiosqlite`, no ORM, no `databases` lib)
3. **Config & Auth** — `config.py`, `auth.py`: env parsing with DB-override
   precedence, `argon2-cffi` password hashing, session cookie handling
   (`Secure` + `SameSite=Strict`), API key verification (SHA-256
   comparison), HMAC anti-CSRF tokens
4. **Setup route** — `/setup`: first-run gate logic, form, user creation,
   auto-generate and persist `session_secret`
5. **Ollama proxy** — `proxy.py` + `routers/api.py`: stream-safe reverse
   proxy to `127.0.0.1:11434`, inference timestamp update at both request
   start and stream completion
6. **Status routes** — `routers/status.py`: disk, GPU (graceful degradation
   when `nvidia-smi` unavailable), inference timing
7. **Admin UI** — `routers/admin.py` + all templates: keys, models, config,
   polling-based model-pull progress
8. **Watchdog** — `watchdog.py`: background task, RunPod REST `/stop` call
9. **s6-overlay config** — service definitions, dependency ordering
10. **Dockerfile** — wire everything together, test build locally
11. **GitHub Actions** — `.github/workflows/docker.yml`: build + push to
    ghcr.io with cosign signing and build manifest (pattern mirrors the
    `chatsune` repository's workflow, adapted for a single image)
12. **README.md** — deployment instructions, `.env.example` documentation

---

## Key Constraints & Decisions

- **No nginx.** FastAPI does everything.
- **No React, no build step.** Jinja2 templates + minimal vanilla JS only.
- **uv** for all Python dependency management. Never `pip install` directly.
- **pnpm** is not used in this project (no Node.js frontend).
- **GPL-3.0** licence. `LICENCE` file is added manually by Chris — do not
  generate one.
- **Single admin user only.** No multi-user support, no roles, no RBAC.
- **Passwords hashed with `argon2-cffi`** (argon2id). No bcrypt.
- **API keys are hashed (SHA-256).** Full key shown exactly once on creation.
- **Ollama is internal only.** `OLLAMA_HOST=127.0.0.1:11434` is set in the
  Dockerfile; port 11434 is not `EXPOSE`d.
- **TLS terminates at the RunPod HTTP proxy.** Container serves plain HTTP
  on `0.0.0.0:8000`. Uvicorn runs with `--proxy-headers
  --forwarded-allow-ips='*'`. Session cookies: `Secure=true`,
  `HttpOnly=true`, `SameSite=Strict`. No in-container HTTPS redirects.
- **Admin-form CSRF** is handled with a short HMAC-signed token (no claims
  — just "this session is authorised right now"), verified on every
  state-changing POST/DELETE.
- **`/v1/*` is not proxied.** Only Ollama-native `/api/*` is exposed. Open
  WebUI and OpenAI-compat clients are out of scope.
- **RunPod auto-shutdown uses `/stop`, not `/terminate`.** Storage and pod
  definition survive; only the GPU billing halts. Upgrading to optional
  `terminate` is a later iteration.
- **Streaming responses must work.** `/api/chat` and `/api/generate` use
  chunked/SSE responses — the proxy must not buffer them.
- **`last_inference_at` is updated twice per request** (start + end/error)
  so that neither long-running streams nor aborted ones cause a false idle
  shutdown.
- **DB config overrides env vars** for any key that exists in both. Env
  vars are first-run defaults only.
- **`session_secret` is auto-generated** on first start and persisted in
  the `config` table — never read from environment.
- **`/status/gpu` degrades gracefully** to `{"gpu": "unavailable"}` (HTTP
  200) when `nvidia-smi` is missing, so the full image runs on non-GPU dev
  machines.
- **Model-pull progress** in the admin UI uses client-side polling (every
  few seconds), not SSE or WebSockets.
- **`/workspace` may not exist** in test environments. The app must create
  `/workspace/db/` on startup if it doesn't exist.

---

## README.md Must Cover

- What this is and why it exists
- RunPod deployment instructions (Network Volume setup, Docker image config,
  port exposure)
- Required and optional environment variables (table)
- First-login walkthrough
- How to point Chatsune at the endpoint (via the new "via CORI" option in
  the Ollama adapter)
- Auto-shutdown explanation (`/stop`, not `/terminate` — what that means
  for billing and for resuming the pod)
- How to disable auto-shutdown (set `shutdown_after_minutes` to 0)
- Licence (GPL-3.0)

---

*This document is the single source of truth. If something is unclear, ask
before implementing. Do not invent behaviour not described here.*
