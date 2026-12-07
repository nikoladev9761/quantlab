"""Atomic local client store for JobSpec.pre_exam_id, ExamReportCards, and comparisons (§2.4, §5.1)."""

from __future__ import annotations

import errno
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from quantlab_core.ir.exam import (
    ArtifactExamTarget,
    ExamComparisonView,
    ExamReportCard,
    ExamSpec,
    SourceExamTarget,
    TopicId,
    TopicScoreCard,
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.name}.{os.getpid()}.part")
    try:
        with part.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, sort_keys=True))
            fh.flush()
            os.fsync(fh.fileno())
        delays_ms = (50, 100, 200, 400, 800)
        for attempt in range(len(delays_ms) + 1):
            try:
                os.replace(part, path)
                return
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EPERM, errno.EBUSY) and not isinstance(
                    exc, PermissionError
                ):
                    raise
                if attempt >= len(delays_ms):
                    raise
                time.sleep(delays_ms[attempt] / 1000.0)
    finally:
        part.unlink(missing_ok=True)


def _exam_card_from_dict(raw: dict[str, Any]) -> ExamReportCard:
    t_raw = dict(raw["target"])
    if t_raw.get("kind") == "artifact":
        target: SourceExamTarget | ArtifactExamTarget = ArtifactExamTarget(
            job_id=str(t_raw.get("job_id", "")),
            artifact_id=str(t_raw.get("artifact_id", "")),
            codec_id=str(t_raw.get("codec_id", "")),
            variant_id=str(t_raw.get("variant_id", "")),
            total_bytes=int(t_raw.get("total_bytes", 0)),
            artifact_dir=str(t_raw.get("artifact_dir", "")),
        )
    else:
        target = SourceExamTarget(
            model_fingerprint=str(t_raw.get("model_fingerprint", "")),
            total_bytes=int(t_raw.get("total_bytes", 0)),
        )

    s_raw = dict(raw["spec"])
    topics_sel: tuple[TopicId, ...] = tuple(s_raw.get("selected_topics", ()))  # type: ignore[assignment]
    suite_mode = str(s_raw.get("suite_mode", "dev"))
    spec = ExamSpec(
        selected_topics=topics_sel,
        suite_mode=suite_mode,  # type: ignore[arg-type]
    )

    topic_cards = tuple(
        TopicScoreCard(
            topic_id=tc["topic_id"],
            label=str(tc["label"]),
            raw_accuracy=float(tc["raw_accuracy"]),
            chance_baseline=float(tc["chance_baseline"]),
            score_10=float(tc["score_10"]),
            n_items=int(tc["n_items"]),
            informative=bool(tc["informative"]),
            small_slice_floor_used=bool(tc.get("small_slice_floor_used", False)),
        )
        for tc in raw.get("topics", ())
    )

    return ExamReportCard(
        exam_id=str(raw["exam_id"]),
        target=target,
        spec=spec,
        numerics_key=str(raw.get("numerics_key", "")),
        topics=topic_cards,
        overall_score_10=float(raw["overall_score_10"]),
        cache_keys_populated=dict(raw.get("cache_keys_populated", {})),
        auto_enable_extended=bool(raw.get("auto_enable_extended", False)),
    )


@dataclass
class StoredJobRecord:
    """Persisted client-side job record linking pre_exam_id across app restarts."""

    job_id: str
    model_source: str
    model_fingerprint: str
    source_bytes: int
    codecs: list[str]
    suite: str
    pre_exam_id: str | None = None
    status: str = "PENDING"
    export_dir: str = ""
    sealed_artifacts: list[dict[str, Any]] = field(default_factory=list)
    updated_at_s: float = field(default_factory=time.time)


class JobStore:
    """Client-side persistence for exams, jobs (pre_exam_id), and exam comparisons."""

    def __init__(self, store_dir: Path | None = None) -> None:
        self.store_dir = store_dir or (Path.home() / ".quantlab" / "client_store")
        self.exams_dir = self.store_dir / "exams"
        self.jobs_dir = self.store_dir / "jobs"
        self.comparisons_dir = self.store_dir / "comparisons"
        self.state_path = self.store_dir / "client_state.json"

    def is_setup_completed(self) -> bool:
        """Return True iff first-install onboarding has already been completed."""
        if not self.state_path.is_file():
            return False
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            return bool(raw.get("setup_completed", False))
        except (OSError, ValueError, TypeError):
            return False

    def mark_setup_completed(self) -> Path:
        """Persist completion of first-install onboarding so subsequent launches use regular mode."""
        existing: dict[str, Any] = {}
        if self.state_path.is_file():
            try:
                raw = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    existing = raw
            except (OSError, ValueError, TypeError):
                existing = {}
        existing["setup_completed"] = True
        existing["setup_completed_at_s"] = time.time()
        _atomic_write_json(self.state_path, existing)
        return self.state_path

    def save_exam(self, card: ExamReportCard) -> Path:
        path = self.exams_dir / f"{card.exam_id}.json"
        _atomic_write_json(path, asdict(card))
        return path

    def load_exam(self, exam_id: str) -> ExamReportCard | None:
        path = self.exams_dir / f"{exam_id}.json"
        if not path.is_file():
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        return _exam_card_from_dict(raw)

    @staticmethod
    def exam_from_dict(raw: dict[str, Any]) -> ExamReportCard:
        return _exam_card_from_dict(raw)

    def save_job(self, rec: StoredJobRecord) -> Path:
        rec.updated_at_s = time.time()
        path = self.jobs_dir / f"{rec.job_id}.json"
        _atomic_write_json(path, asdict(rec))
        return path

    def load_job(self, job_id: str) -> StoredJobRecord | None:
        path = self.jobs_dir / f"{job_id}.json"
        if not path.is_file():
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        return StoredJobRecord(
            job_id=str(raw["job_id"]),
            model_source=str(raw["model_source"]),
            model_fingerprint=str(raw.get("model_fingerprint", "")),
            source_bytes=int(raw.get("source_bytes", 0)),
            codecs=list(raw.get("codecs", ())),
            suite=str(raw.get("suite", "core-v2")),
            pre_exam_id=raw.get("pre_exam_id"),
            status=str(raw.get("status", "PENDING")),
            export_dir=str(raw.get("export_dir", "")),
            sealed_artifacts=list(raw.get("sealed_artifacts", ())),
            updated_at_s=float(raw.get("updated_at_s", 0.0)),
        )

    def list_jobs(self) -> list[StoredJobRecord]:
        if not self.jobs_dir.exists():
            return []
        records: list[StoredJobRecord] = []
        for fp in sorted(self.jobs_dir.glob("*.json")):
            loaded = self.load_job(fp.stem)
            if loaded is not None:
                records.append(loaded)
        records.sort(key=lambda r: r.updated_at_s, reverse=True)
        return records

    def save_comparison(self, job_id: str, view: ExamComparisonView) -> Path:
        """Persist comparison snapshot separately without ever touching sealed report.json."""
        path = self.comparisons_dir / f"{job_id}.json"
        _atomic_write_json(path, asdict(view))
        return path
