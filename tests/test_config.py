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
