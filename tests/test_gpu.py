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
