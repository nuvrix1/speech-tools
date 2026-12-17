"""Check current NVIDIA GPU capacity without initializing CUDA.

This is a point-in-time check, not a reservation: another process can begin
using the GPU after the query. Call it immediately before each GPU transcription.
"""

from __future__ import annotations

import csv
import io
import subprocess


_QUERY_COMMAND = [
    "nvidia-smi",
    "--query-gpu=index,memory.free,memory.used,utilization.gpu",
    "--format=csv,noheader,nounits",
]
_FIELDS = ("index", "memory_free_mib", "memory_used_mib", "utilization_gpu_percent")


def parse_gpu_query(output: str) -> list[dict[str, int]]:
    """Parse numeric ``nvidia-smi`` query CSV, failing on unavailable data."""
    records: list[dict[str, int]] = []
    indices: set[int] = set()
    try:
        for row in csv.reader(io.StringIO(output), strict=True):
            if not row or all(not field.strip() for field in row):
                continue
            if len(row) != len(_FIELDS):
                raise RuntimeError("Cannot check GPU capacity: nvidia-smi returned an unexpected CSV row")
            try:
                values = [int(field.strip()) for field in row]
            except ValueError as exc:
                raise RuntimeError(
                    "Cannot check GPU capacity: nvidia-smi returned unavailable or nonnumeric GPU data"
                ) from exc
            record = dict(zip(_FIELDS, values))
            if any(value < 0 for value in values) or record["utilization_gpu_percent"] > 100:
                raise RuntimeError("Cannot check GPU capacity: nvidia-smi returned invalid GPU measurements")
            if record["index"] in indices:
                raise RuntimeError("Cannot check GPU capacity: nvidia-smi returned duplicate GPU indices")
            indices.add(record["index"])
            records.append(record)
    except csv.Error as exc:
        raise RuntimeError("Cannot check GPU capacity: nvidia-smi returned malformed CSV") from exc

    if not records:
        raise RuntimeError("Cannot check GPU capacity: nvidia-smi reported no NVIDIA GPUs")
    return records


def query_gpu() -> list[dict[str, int]]:
    """Query free/used VRAM and utilization with a five-second timeout."""
    try:
        result = subprocess.run(
            _QUERY_COMMAND,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("Cannot check GPU capacity: nvidia-smi was not found") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Cannot check GPU capacity: nvidia-smi timed out after 5 seconds") from exc
    except OSError as exc:
        raise RuntimeError(f"Cannot check GPU capacity: nvidia-smi could not run ({exc})") from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "no diagnostic output").strip()[:500]
        raise RuntimeError(f"Cannot check GPU capacity: nvidia-smi failed (exit {result.returncode}): {detail}")
    return parse_gpu_query(result.stdout)


def require_gpu_capacity(min_free_mib: int = 0, max_utilization: int = 100) -> dict[str, int]:
    """Return GPU 0's measurements if it has capacity for a transcription.

    A fresh query runs on every call. Other GPU indices are never selected
    because the local ASR runtime is configured to use CUDA device 0.
    """
    if isinstance(min_free_mib, bool) or not isinstance(min_free_mib, int) or min_free_mib < 0:
        raise ValueError("min_free_mib must be a nonnegative integer")
    if (
        isinstance(max_utilization, bool)
        or not isinstance(max_utilization, int)
        or not 0 <= max_utilization <= 100
    ):
        raise ValueError("max_utilization must be an integer between 0 and 100")

    records = query_gpu()
    gpu = next((record for record in records if record["index"] == 0), None)
    if gpu is None:
        raise RuntimeError("GPU transcription skipped: NVIDIA GPU 0 was not reported by nvidia-smi")

    free = gpu["memory_free_mib"]
    used = gpu["memory_used_mib"]
    utilization = gpu["utilization_gpu_percent"]
    if free < min_free_mib or utilization > max_utilization:
        raise RuntimeError(
            "GPU transcription skipped: GPU 0 is busy or has insufficient free VRAM "
            f"({free} MiB free, {used} MiB used, {utilization}% utilization; "
            f"requires at least {min_free_mib} MiB free and at most {max_utilization}% utilization). "
            "Another program may be using it; run the transcription again when capacity is available."
        )
    return gpu
