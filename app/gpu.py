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
