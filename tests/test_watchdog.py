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


async def test_tick_skips_when_inference_in_flight(db):
    """Even if idle threshold exceeded, an active stream blocks shutdown."""
    from datetime import datetime, timezone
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
    with freeze_time("2026-04-14 12:30:00"):  # 30 min idle, far above threshold
        with patch("app.watchdog.stop_pod", stop):
            await watchdog_tick(
                db=db, settings=settings, active_inferences=1
            )
    stop.assert_not_awaited()
