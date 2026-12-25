"""ULID generator, crash-safe job ledger, and resume reconciliation (§4.2, §6.2, §9.2)."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from quantlab_engine.codecs.base_helpers import os_replace_with_retry
from quantlab_engine.scheduler.export_store import (
    generate_ulid,
    purge_unsealed_staging,
    verify_sealed_artifact_dir,
)


@dataclass
class JobLedger:
    """Crash-safe per-job progress ledger persisted atomically in /export/<job_id>/ledger.json."""

    job_id: str
    model_source: str
    suite: str
    status: str = "RUNNING"
    completed_tracks: list[str] = field(default_factory=list)
    failed_tracks: dict[str, str] = field(default_factory=dict)
    sealed_artifacts: dict[str, dict[str, Any]] = field(default_factory=dict)
    ewma_state: dict[str, Any] = field(default_factory=dict)
    updated_at_s: float = field(default_factory=time.time)


def load_job_ledger(job_dir: Path) -> JobLedger | None:
    """Load job ledger if present and valid."""
    path = job_dir / "ledger.json"
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return JobLedger(
            job_id=str(raw["job_id"]),
            model_source=str(raw.get("model_source", "")),
            suite=str(raw.get("suite", "core-v2")),
            status=str(raw.get("status", "RUNNING")),
            completed_tracks=list(raw.get("completed_tracks", ())),
            failed_tracks=dict(raw.get("failed_tracks", {})),
            sealed_artifacts=dict(raw.get("sealed_artifacts", {})),
            ewma_state=dict(raw.get("ewma_state", {})),
            updated_at_s=float(raw.get("updated_at_s", 0.0)),
        )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def save_job_ledger(job_dir: Path, ledger: JobLedger) -> Path:
    """Persist JobLedger atomically via .part -> fsync -> os_replace_with_retry."""
    job_dir.mkdir(parents=True, exist_ok=True)
    ledger.updated_at_s = time.time()
    path = job_dir / "ledger.json"
    part = job_dir / f".ledger-{generate_ulid()}.json.part"
    try:
        with part.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(ledger), indent=2, sort_keys=True))
            fh.flush()
            os.fsync(fh.fileno())
        os_replace_with_retry(part, path)
    finally:
        part.unlink(missing_ok=True)
    return path


def reconcile_on_resume(job_dir: Path) -> tuple[list[Path], dict[str, dict[str, Any]]]:
    """Purge all unsealed .staging-* leftovers and recover already-sealed tracks (§4.2, §9.2)."""
    purged = purge_unsealed_staging(job_dir)
    sealed_by_codec: dict[str, dict[str, Any]] = {}
    if not job_dir.exists():
        return purged, sealed_by_codec

    for entry in sorted(job_dir.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        verified = verify_sealed_artifact_dir(entry, check_hashes=False)
        if verified is not None:
            codec_id = str(verified.get("codec_id", ""))
            if codec_id:
                sealed_by_codec[codec_id] = {
                    **verified,
                    "artifact_dir": str(entry),
                }
    return purged, sealed_by_codec
