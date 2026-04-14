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
