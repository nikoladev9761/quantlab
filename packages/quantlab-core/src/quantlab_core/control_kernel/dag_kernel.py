"""Pure functional 5D Resource-Vector PipelineDAGKernel shared by runner and CI verifier."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from quantlab_core.ir.resource_vector import ResourceVector


@dataclass(frozen=True)
class StageNode:
    """Single DAG execution stage with 5D resource footprint and track affiliation."""

    stage_id: str
    track_id: str
    resources: ResourceVector
    depends_on: tuple[str, ...] = ()
    priority: int = 0


@dataclass(frozen=True)
class DAGState:
    """Immutable snapshot of the 5D resource-constrained DAG scheduler."""

    nodes: dict[str, StageNode]
    active: frozenset[str] = frozenset()
    completed: frozenset[str] = frozenset()
    failed_tracks: frozenset[str] = frozenset()
    capacity: ResourceVector = field(default_factory=lambda: ResourceVector(0, 0, 0, 0, 1))
    t0_s: float = 0.0
    limit_s: float = 0.0
    finalize_s: float = 0.0


def add_resources(a: ResourceVector, b: ResourceVector) -> ResourceVector:
    """Componentwise sum of two 5D resource footprints."""
    gpu_sum = a.gpu_tokens + b.gpu_tokens
    return ResourceVector(
        vram_bytes=a.vram_bytes + b.vram_bytes,
        ram_plus_shm_bytes=a.ram_plus_shm_bytes + b.ram_plus_shm_bytes,
        scratch_disk_bytes=a.scratch_disk_bytes + b.scratch_disk_bytes,
        export_disk_bytes=a.export_disk_bytes + b.export_disk_bytes,
        gpu_tokens=1 if gpu_sum >= 1 else 0,
    )


def used_resources(state: DAGState) -> ResourceVector:
    """Exact 5D resources currently held by active stages."""
    vram = 0
    ram = 0
    scratch = 0
    export = 0
    gpu = 0
    for sid in state.active:
        r = state.nodes[sid].resources
        vram += r.vram_bytes
        ram += r.ram_plus_shm_bytes
        scratch += r.scratch_disk_bytes
        export += r.export_disk_bytes
        gpu += r.gpu_tokens
    return ResourceVector(
        vram_bytes=vram,
        ram_plus_shm_bytes=ram,
        scratch_disk_bytes=scratch,
        export_disk_bytes=export,
        gpu_tokens=1 if gpu >= 1 else 0,
    )


def active_gpu_tokens(state: DAGState) -> int:
    """Raw sum of GPU tokens held by active stages (must never exceed 1)."""
    return sum(state.nodes[sid].resources.gpu_tokens for sid in state.active)


def fits_capacity(
    req: ResourceVector,
    active_raw_vram: int,
    active_raw_ram: int,
    active_raw_scratch: int,
    active_raw_export: int,
    active_raw_gpu: int,
    cap: ResourceVector,
) -> bool:
    """Check 5D resource ceiling and strict GPU exclusivity (gpu_tokens <= 1)."""
    if active_raw_gpu + req.gpu_tokens > min(1, int(cap.gpu_tokens)):
        return False
    if active_raw_vram + req.vram_bytes > cap.vram_bytes:
        return False
    if active_raw_ram + req.ram_plus_shm_bytes > cap.ram_plus_shm_bytes:
        return False
    if active_raw_scratch + req.scratch_disk_bytes > cap.scratch_disk_bytes:
        return False
    return active_raw_export + req.export_disk_bytes <= cap.export_disk_bytes


def budget_allows_start(state: DAGState, now_s: float) -> bool:
    """Monotonic wall-clock budget check reserving finalize_s before expiry."""
    if state.limit_s <= 0.0:
        return True
    remaining = state.limit_s - max(0.0, now_s - state.t0_s)
    return remaining > state.finalize_s


class PipelineDAGKernel:
    """Pure functional DAG transition kernel used by PipelineRunner and pipeline_model.py."""

    @staticmethod
    def schedule_ready(state: DAGState, now_s: float) -> tuple[DAGState, tuple[StageNode, ...]]:
        """Select maximally overlapping ready stages fitting within 5D capacity and budget."""
        if not budget_allows_start(state, now_s):
            return state, ()

        vram = sum(state.nodes[s].resources.vram_bytes for s in state.active)
        ram = sum(state.nodes[s].resources.ram_plus_shm_bytes for s in state.active)
        scratch = sum(state.nodes[s].resources.scratch_disk_bytes for s in state.active)
        export = sum(state.nodes[s].resources.export_disk_bytes for s in state.active)
        gpu = active_gpu_tokens(state)

        candidates = [
            node
            for sid, node in state.nodes.items()
            if sid not in state.active
            and sid not in state.completed
            and node.track_id not in state.failed_tracks
            and all(dep in state.completed for dep in node.depends_on)
        ]
        candidates.sort(key=lambda n: (-n.priority, n.resources.gpu_tokens, n.stage_id))

        started: list[StageNode] = []
        new_active = set(state.active)
        for node in candidates:
            r = node.resources
            if fits_capacity(r, vram, ram, scratch, export, gpu, state.capacity):
                vram += r.vram_bytes
                ram += r.ram_plus_shm_bytes
                scratch += r.scratch_disk_bytes
                export += r.export_disk_bytes
                gpu += r.gpu_tokens
                new_active.add(node.stage_id)
                started.append(node)

        return replace(state, active=frozenset(new_active)), tuple(started)

    @staticmethod
    def complete_stage(state: DAGState, stage_id: str) -> DAGState:
        """Mark an active stage completed and release its 5D resources."""
        if stage_id not in state.active:
            raise KeyError(f"Stage '{stage_id}' is not currently active")
        new_active = state.active - {stage_id}
        new_completed = state.completed | {stage_id}
        return replace(state, active=new_active, completed=new_completed)

    @staticmethod
    def fail_stage(state: DAGState, stage_id: str) -> DAGState:
        """Fail a stage and isolate failure strictly to its own track."""
        if stage_id not in state.active:
            raise KeyError(f"Stage '{stage_id}' is not currently active")
        node = state.nodes[stage_id]
        new_active = state.active - {stage_id}
        new_failed = state.failed_tracks | {node.track_id}
        return replace(state, active=new_active, failed_tracks=new_failed)

    @staticmethod
    def is_done(state: DAGState) -> bool:
        """Return True when no active or runnable stages remain."""
        if state.active:
            return False
        for sid, node in state.nodes.items():
            if (
                sid not in state.completed
                and node.track_id not in state.failed_tracks
                and all(dep in state.completed for dep in node.depends_on)
            ):
                return False
        return True
