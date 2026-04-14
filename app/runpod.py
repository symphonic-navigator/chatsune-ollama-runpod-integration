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
