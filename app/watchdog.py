"""Idle-shutdown background task."""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone

from app.config import Settings
from app.runpod import RunPodError, stop_pod

log = logging.getLogger("cori.watchdog")


async def watchdog_tick(
    *, db, settings: Settings, active_inferences: int = 0
) -> None:
    resolved = await settings.resolved(db)

    if not (resolved.runpod_pod_id and resolved.runpod_api_key):
        return
    if resolved.shutdown_after_minutes <= 0:
        return
    if active_inferences > 0:
        return  # never stop the pod while a stream is in flight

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
    *, db, settings: Settings, app=None, interval_seconds: int = 60
) -> None:
    while True:
        try:
            inflight = (
                getattr(app.state, "active_inferences", 0) if app else 0
            )
            await watchdog_tick(
                db=db, settings=settings, active_inferences=inflight
            )
        except Exception:
            log.exception("watchdog_tick raised")
        await asyncio.sleep(interval_seconds)
