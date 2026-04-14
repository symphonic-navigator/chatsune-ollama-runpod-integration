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
2. Create the admin user (password >= 8 chars).
3. Go to **API keys** -> **Generate** -> copy the `cori_...` key (shown once).
4. Go to **Models** -> **Pull** a model of your choice.
5. Go to **Config** to adjust the idle timeout or enter RunPod credentials.

## Pointing Chatsune at CORI

In Chatsune's Ollama adapter, choose the new **via CORI** option and
provide:

- Endpoint: `https://<pod-id>-8000.proxy.runpod.net`
- API key: the `cori_...` key from the admin UI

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
