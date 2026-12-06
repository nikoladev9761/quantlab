"""5D ResourceVector definition checked by VerdictPlanner and PipelineDAGKernel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ResourceVector:
    """5D resource footprint checked atomically by VerdictPlanner and PipelineDAGKernel."""

    vram_bytes: int
    ram_plus_shm_bytes: int              # Host cgroup RAM including explicit /dev/shm allocations
    scratch_disk_bytes: int              # /data volume (HF cache, profiler cache, GCS staging)
    export_disk_bytes: int               # /export host drive (winning artifacts only in SSD_ENDURANCE)
    gpu_tokens: Literal[0, 1]            # 1 = exclusive GPU execution; 0 = CPU/network overlap allowed
