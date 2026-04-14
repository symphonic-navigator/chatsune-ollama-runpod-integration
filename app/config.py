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
