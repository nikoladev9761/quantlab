"""Crash-safe LocalExportStore implementing Atomic /export Staging + GateKernel verification (§4.2, §5.1)."""

from __future__ import annotations

import gzip
import json
import os
import secrets
import shutil
import threading
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from quantlab_core.gate_kernel import verify_publish_allowed
from quantlab_core.ir import (
    ExamItemRecord,
    GateIntegrityError,
    GatePolicy,
    ModelTopology,
    PerItemOutcome,
    RecipeIR,
    Report,
    RuntimeCheckResult,
    SealedArtifact,
)
from quantlab_core.licenses import (
    detect_model_license,
    is_license_allowlisted,
    propagate_license_and_notices,
)
from quantlab_core.ports import ArtifactStore, QuantCodec, RawCandidateHandle, StageContext
from quantlab_core.report import (
    build_reproduce_command,
    render_model_card,
    render_report_markdown,
    render_reproduce_markdown,
)

from quantlab_engine.codecs.base_helpers import os_replace_with_retry, sha256_file_dontneed

_CROCKFORD_B32 = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_ULID_LOCK = threading.Lock()
_LAST_ULID_MS = 0
_LAST_ULID_RAND = 0

_ACTIVE_PUBLISH_LOCK = threading.Lock()
_ACTIVE_PUBLISH_COUNTS: dict[Path, int] = {}
_FINAL_DIR_LOCKS: dict[Path, threading.Lock] = {}


def _resolve_path_safe(path: Path) -> Path:
    try:
        return path.resolve()
    except OSError:
        return path


def _is_active_publish_path(path: Path) -> bool:
    resolved = _resolve_path_safe(path)
    with _ACTIVE_PUBLISH_LOCK:
        return _ACTIVE_PUBLISH_COUNTS.get(resolved, 0) > 0


def _get_final_dir_lock(path: Path) -> threading.Lock:
    resolved = _resolve_path_safe(path)
    with _ACTIVE_PUBLISH_LOCK:
        lk = _FINAL_DIR_LOCKS.get(resolved)
        if lk is None:
            lk = threading.Lock()
            _FINAL_DIR_LOCKS[resolved] = lk
        return lk


def generate_ulid() -> str:
    """Generate a 26-character monotonic Crockford Base32 ULID using stdlib only."""
    global _LAST_ULID_MS, _LAST_ULID_RAND
    with _ULID_LOCK:
        now_ms = int(time.time() * 1000)
        if now_ms <= _LAST_ULID_MS:
            _LAST_ULID_RAND += 1
            rand80 = _LAST_ULID_RAND & ((1 << 80) - 1)
        else:
            _LAST_ULID_MS = now_ms
            rand80 = secrets.randbits(80)
            _LAST_ULID_RAND = rand80

    val = (now_ms << 80) | rand80
    chars = ["0"] * 26
    for idx in range(25, -1, -1):
        chars[idx] = _CROCKFORD_B32[val & 0x1F]
        val >>= 5
    return "".join(chars)


def atomic_write_text_with_retry(dest_path: Path, text: str) -> None:
    """Write text to .part -> flush -> fsync -> os_replace_with_retry (§4.2)."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(f".{dest_path.name}.{generate_ulid()}.part")
    try:
        with part_path.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os_replace_with_retry(part_path, dest_path)
    finally:
        part_path.unlink(missing_ok=True)


def verify_sealed_artifact_dir(
    artifact_dir: Path,
    *,
    check_hashes: bool = False,
) -> dict[str, Any] | None:
    """Validate ARTIFACT_VERIFIED.json and listed artifact files; return manifest or None."""
    verified_path = artifact_dir / "ARTIFACT_VERIFIED.json"
    if not verified_path.is_file():
        return None
    try:
        manifest = json.loads(verified_path.read_text(encoding="utf-8"))
        file_sha = manifest.get("file_sha256")
        if not isinstance(file_sha, dict) or not file_sha:
            return None
        for rel, expected in file_sha.items():
            fp = artifact_dir / str(rel)
            if not fp.is_file():
                return None
            if check_hashes and sha256_file_dontneed(fp) != expected:
                return None
        if not (artifact_dir / "report.json").is_file():
            return None
        return dict(manifest)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def purge_unsealed_staging(
    root_dir: Path,
    *,
    skip_paths: Collection[Path] = (),
    include_root_parts: bool = True,
    skip_fn: Callable[[Path], bool] | None = None,
) -> list[Path]:
    """Delete unsealed .staging-* dirs, orphan .part files, and incomplete artifact dirs (§4.2, §9.1)."""
    purged: list[Path] = []
    if not root_dir.exists():
        return purged

    resolved_skips: set[Path] = {_resolve_path_safe(sp) for sp in skip_paths}

    def _is_skipped(candidate: Path) -> bool:
        if resolved_skips and _resolve_path_safe(candidate) in resolved_skips:
            return True
        return bool(skip_fn is not None and skip_fn(candidate))

    # 1. Purge all unsealed .staging-* directories
    for entry in sorted(root_dir.rglob(".staging-*")):
        if _is_skipped(entry):
            continue
        if entry.is_dir() and not (entry / "ARTIFACT_VERIFIED.json").is_file():
            if _is_skipped(entry):
                continue
            shutil.rmtree(entry, ignore_errors=True)
            purged.append(entry)

    # 2. Purge incomplete non-hidden artifact dirs lacking ARTIFACT_VERIFIED.json
    #    (protects against kill -9 after os_replace but before ARTIFACT_VERIFIED.json seal)
    for child in sorted(root_dir.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        if _is_skipped(child):
            continue
        if (child / "ARTIFACT_VERIFIED.json").is_file():
            continue
        with _get_final_dir_lock(child):
            if not child.is_dir() or _is_skipped(child):
                continue
            if (child / "ARTIFACT_VERIFIED.json").is_file():
                continue
            has_artifact_markers = (
                (child / "report.json").exists()
                or any(child.glob("*.part"))
                or any(child.glob("*.safetensors"))
                or any(child.glob("*.gguf"))
            )
            if has_artifact_markers:
                shutil.rmtree(child, ignore_errors=True)
                purged.append(child)

    # 3. Purge stray .part files directly under root_dir (e.g. interrupted ledger/manifest writes)
    if include_root_parts:
        for part in sorted(root_dir.glob("*.part")):
            if part.is_file() and not _is_skipped(part):
                part.unlink(missing_ok=True)
                purged.append(part)

    return purged


def write_distilled_items_gz(
    dest_path: Path,
    items_by_task: Mapping[str, Sequence[PerItemOutcome]],
) -> str:
    """Persist distilled uint8 correctness records to items/candidate.jsonl.gz (~180 KB)."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(f".{dest_path.name}.{generate_ulid()}.part")
    try:
        with gzip.open(tmp_path, "wt", encoding="utf-8") as gz:
            for task_id in sorted(items_by_task.keys()):
                for it in items_by_task[task_id]:
                    gz.write(
                        json.dumps(
                            {
                                "t": it.task_id,
                                "d": int(it.doc_id),
                                "h": it.prompt_sha256_64,
                                "c": int(it.correct),
                                "p": float(it.chance),
                                "s": it.stratum,
                            },
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
        os_replace_with_retry(tmp_path, dest_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return sha256_file_dontneed(dest_path)


def load_distilled_items_gz(path: Path) -> dict[str, list[ExamItemRecord]]:
    """Load distilled items/candidate.jsonl.gz for 0-cost ArtifactExamTarget reuse (§5.1)."""
    out: dict[str, list[ExamItemRecord]] = {}
    if not path.exists():
        return out
    with gzip.open(path, "rt", encoding="utf-8") as gz:
        for line in gz:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rec = ExamItemRecord(
                task_id=str(row["t"]),
                doc_id=int(row["d"]),
                prompt_sha256_64=str(row["h"]),
                correct=int(row["c"]),
                chance=float(row.get("p", 0.25)),
                stratum=str(row.get("s", "default")),
            )
            out.setdefault(rec.task_id, []).append(rec)
    return out


class LocalExportStore(ArtifactStore):
    """Writes verified artifacts once into /export/<job>/<artifact> via .staging-<ulid>."""

    def __init__(self, export_root: Path) -> None:
        self.export_root = export_root

    def publish(
        self,
        *,
        job_id: str,
        artifact_id: str,
        topology: ModelTopology,
        codec: QuantCodec,
        candidate: RawCandidateHandle,
        recipe: RecipeIR,
        gate_policy: GatePolicy,
        alpha_used: float,
        baseline_items: Mapping[str, Sequence[PerItemOutcome]],
        candidate_items: Mapping[str, Sequence[PerItemOutcome]],
        suite_tasks: Sequence[str],
        ctx: StageContext,
        runtime_check: RuntimeCheckResult | None = None,
        runtime_check_fn: Callable[[Path], RuntimeCheckResult] | None = None,
        report_extra: dict[str, Any] | None = None,
    ) -> tuple[SealedArtifact, Report]:
        job_dir = self.export_root / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        # Invariant 1: Independent GateKernel + >=4-bit + full-suite verification BEFORE any disk write
        decision = verify_publish_allowed(
            recipe=recipe,
            policy=gate_policy,
            alpha_used=alpha_used,
            baseline_items=baseline_items,
            candidate_items=candidate_items,
            suite_tasks=suite_tasks,
        )

        staging_dir = job_dir / f".staging-{generate_ulid()}"
        final_dir = job_dir / artifact_id
        staging_resolved = _resolve_path_safe(staging_dir)
        final_resolved = _resolve_path_safe(final_dir)

        with _ACTIVE_PUBLISH_LOCK:
            _ACTIVE_PUBLISH_COUNTS[staging_resolved] = _ACTIVE_PUBLISH_COUNTS.get(staging_resolved, 0) + 1
            _ACTIVE_PUBLISH_COUNTS[final_resolved] = _ACTIVE_PUBLISH_COUNTS.get(final_resolved, 0) + 1

        try:
            purge_unsealed_staging(
                job_dir,
                skip_fn=_is_active_publish_path,
                include_root_parts=False,
            )
            staging_dir.mkdir(parents=True, exist_ok=True)

            # 1. Materialize weights cleanly into staging_dir (raises GateIntegrityError on drift)
            written_paths = codec.persist_artifact(candidate, staging_dir, ctx)
            _ = written_paths

            # 1b. Enforce runtime verification BEFORE sealing report.json / ARTIFACT_VERIFIED.json (F-09)
            eff_runtime_check = runtime_check
            if eff_runtime_check is None and runtime_check_fn is not None:
                eff_runtime_check = runtime_check_fn(staging_dir)
            if eff_runtime_check is not None and not eff_runtime_check.passed:
                raise GateIntegrityError(
                    f"Runtime verification failed: {eff_runtime_check.metric_name}={eff_runtime_check.value} "
                    f"({eff_runtime_check.details})"
                )
            if eff_runtime_check is None and runtime_check_fn is not None and not gate_policy.test_mode:
                raise GateIntegrityError(
                    "Runtime verification is required before publishing production artifacts"
                )

            # 2. Distill candidate per-item logs into items/candidate.jsonl.gz
            items_gz_path = staging_dir / "items" / "candidate.jsonl.gz"
            write_distilled_items_gz(items_gz_path, candidate_items)

            # 2b. Detect license & propagate LICENSE/NOTICE files BEFORE hashing file_sha256 (§1.4, §4.2)
            src_dir = Path(topology.source_path)
            lic_info = detect_model_license(src_dir)
            lic_allowlisted = bool(lic_info.allowlisted and is_license_allowlisted(lic_info.spdx_id))
            propagate_license_and_notices(src_dir, staging_dir, include_lgpl_qt_notice=False)

            report_warnings: list[dict[str, Any]] = []
            if not lic_allowlisted:
                report_warnings.append(
                    {
                        "code": "license_not_allowlisted",
                        "spdx_id": lic_info.spdx_id,
                        "allowlisted": False,
                        "source": lic_info.source,
                        "message": (
                            f"Model license '{lic_info.spdx_id}' (source: {lic_info.source}) "
                            "is not in the QuantLab SPDX allowlist."
                        ),
                    }
                )

            # 3. Compute sorted SHA-256 manifest for all artifact files (including LICENSE/NOTICE) inside staging_dir
            file_sha256: dict[str, str] = {}
            total_bytes = 0
            for fp in sorted(staging_dir.rglob("*")):
                if fp.is_file() and fp.name not in (
                    "report.json",
                    "report.md",
                    "REPRODUCE.md",
                    "MODEL_CARD.md",
                    "ARTIFACT_VERIFIED.json",
                ):
                    rel = fp.relative_to(staging_dir).as_posix()
                    file_sha256[rel] = sha256_file_dontneed(fp)
                    total_bytes += fp.stat().st_size

            suite_name = str((report_extra or {}).get("suite", "core-v2"))
            repro_cmd = build_reproduce_command(
                model_source=topology.source_path,
                artifact_dir=str(final_dir),
                codec_id=codec.codec_id,
                suite=suite_name,
            )

            report = Report(
                job_id=job_id,
                artifact_id=artifact_id,
                model_id=topology.model_id,
                model_fingerprint=topology.behavior_fingerprint,
                codec_id=codec.codec_id,
                variant_id=recipe.variant_id,
                recipe_summary={
                    "global_defaults": recipe.global_defaults,
                    "tensor_count": len(recipe.tensor_assignments),
                    "transform": asdict(recipe.transform) if recipe.transform else None,
                    "calibration": asdict(recipe.calibration) if recipe.calibration else None,
                    "rationale": recipe.rationale,
                    "license": {
                        "spdx_id": lic_info.spdx_id,
                        "allowlisted": lic_allowlisted,
                        "source": lic_info.source,
                        "license_files": list(lic_info.license_files),
                        "notice_files": list(lic_info.notice_files),
                    },
                },
                user_topics=tuple(gate_policy.user_topics),  # type: ignore[arg-type]
                gate_policy=asdict(gate_policy),
                gate_decision=asdict(decision),
                artifact_bytes=total_bytes,
                file_sha256=file_sha256,
                runtime_check=asdict(eff_runtime_check) if eff_runtime_check else None,
                eval_mode="hf-ref-v2",
                attestation_scope="local_self_reported",
                reproduce_cmd=repro_cmd,
                warnings=tuple(report_warnings),
            ).with_digest()

            atomic_write_text_with_retry(
                staging_dir / "report.json",
                json.dumps(asdict(report), indent=2, sort_keys=True),
            )
            atomic_write_text_with_retry(
                staging_dir / "report.md",
                render_report_markdown(report),
            )
            atomic_write_text_with_retry(
                staging_dir / "REPRODUCE.md",
                render_reproduce_markdown(
                    job_id=job_id,
                    artifact_id=artifact_id,
                    model_id=topology.model_id,
                    model_source=topology.source_path,
                    artifact_dir=str(final_dir),
                    codec_id=codec.codec_id,
                    variant_id=recipe.variant_id,
                    suite=suite_name,
                    reproduce_cmd=repro_cmd,
                ),
            )
            model_card_path = staging_dir / "MODEL_CARD.md"
            atomic_write_text_with_retry(
                model_card_path,
                render_model_card(report, license_spdx=lic_info.spdx_id),
            )

            # 4. Include MODEL_CARD.md (+ already-hashed LICENSE/NOTICE) in ARTIFACT_VERIFIED.json manifest
            verified_file_sha256 = dict(file_sha256)
            verified_file_sha256["MODEL_CARD.md"] = sha256_file_dontneed(model_card_path)
            verified_file_sha256 = dict(sorted(verified_file_sha256.items()))
            verified_total_bytes = total_bytes + model_card_path.stat().st_size

            # Atomic staging rename with Defender backoff, then fsync seal ARTIFACT_VERIFIED.json LAST
            verified_path = final_dir / "ARTIFACT_VERIFIED.json"
            verified_payload = {
                "job_id": job_id,
                "artifact_id": artifact_id,
                "codec_id": codec.codec_id,
                "variant_id": recipe.variant_id,
                "report_sha256": report.report_sha256,
                "total_bytes": verified_total_bytes,
                "file_sha256": verified_file_sha256,
            }
            with _get_final_dir_lock(final_resolved):
                if final_dir.exists():
                    shutil.rmtree(final_dir, ignore_errors=True)
                os_replace_with_retry(staging_dir, final_dir)
                atomic_write_text_with_retry(
                    verified_path,
                    json.dumps(verified_payload, indent=2, sort_keys=True),
                )

            return (
                SealedArtifact(
                    artifact_id=artifact_id,
                    job_id=job_id,
                    codec_id=codec.codec_id,
                    variant_id=recipe.variant_id,
                    artifact_dir=str(final_dir),
                    total_bytes=verified_total_bytes,
                    file_sha256=verified_file_sha256,
                    gate_decision=decision,
                    report_path=str(final_dir / "report.json"),
                    reproduce_path=str(final_dir / "REPRODUCE.md"),
                    verified_manifest_path=str(verified_path),
                ),
                report,
            )
        except Exception:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise
        finally:
            with _ACTIVE_PUBLISH_LOCK:
                for p in (staging_resolved, final_resolved):
                    cnt = _ACTIVE_PUBLISH_COUNTS.get(p, 0) - 1
                    if cnt <= 0:
                        _ACTIVE_PUBLISH_COUNTS.pop(p, None)
                    else:
                        _ACTIVE_PUBLISH_COUNTS[p] = cnt
                if len(_FINAL_DIR_LOCKS) > 256:
                    stale_keys = [
                        k
                        for k, lk in _FINAL_DIR_LOCKS.items()
                        if k not in _ACTIVE_PUBLISH_COUNTS and not lk.locked()
                    ]
                    for k in stale_keys:
                        _FINAL_DIR_LOCKS.pop(k, None)
