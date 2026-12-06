"""Pydantic v2 schemas for the JSONL v2 stdio worker protocol (§8)."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from quantlab_core.ir.exam import (
    ArtifactExamTarget,
    ExamSpec,
    ExamTarget,
    SourceExamTarget,
    TopicId,
)
from quantlab_core.ir.topology import VALID_TOPIC_IDS

PROTOCOL_VERSION: Literal[2] = 2


class _ProtocolBase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    protocol_version: Literal[2] = PROTOCOL_VERSION


# ---------------------------------------------------------------------------
# Client -> Worker Requests
# ---------------------------------------------------------------------------


class HelloRequest(_ProtocolBase):
    type: Literal["hello"] = "hello"
    client_version: str = "0.1.0"


class HostStatusUpdate(_ProtocolBase):
    type: Literal["host_status"] = "host_status"
    export_disk_free_bytes: int = Field(ge=0)
    scratch_disk_free_bytes: int = Field(ge=0)
    ram_available_bytes: int = Field(ge=0)
    wsl_vm_working_set_bytes: int = Field(default=0, ge=0)
    timestamp_s: float = 0.0


class StartJobRequest(_ProtocolBase):
    type: Literal["start_job"] = "start_job"
    job_id: str = Field(min_length=1)
    model_source: str = Field(min_length=1)
    codecs: list[str] = Field(min_length=1)
    suite: str = "core-v2"
    threshold_avg: float = 0.95
    floor_task: float | None = 0.90
    familywise_confidence: float = 0.95
    user_topics: list[str] = Field(default_factory=list)
    pre_exam_id: str | None = None
    persistence: str = "ssd_endurance"
    resume: bool = False
    out_dir: str = "/export"
    scratch_dir: str = "/data"
    limit_per_task: int | None = None
    run_probe: bool = False
    test_mode: bool = False
    publish: bool = True
    extra: dict[str, Any] = Field(default_factory=dict)


class RunExamRequest(_ProtocolBase):
    type: Literal["run_exam"] = "run_exam"
    request_id: str = Field(min_length=1)
    model_source: str = Field(min_length=1)
    target: dict[str, Any]
    spec: dict[str, Any]
    dev_limit: int | None = 50


class CancelJobRequest(_ProtocolBase):
    type: Literal["cancel_job"] = "cancel_job"
    job_id: str = Field(min_length=1)
    reason: str = "user_cancelled"


class ShutdownRequest(_ProtocolBase):
    type: Literal["shutdown"] = "shutdown"


ClientMessage = Annotated[
    HelloRequest | HostStatusUpdate | StartJobRequest | RunExamRequest | CancelJobRequest | ShutdownRequest,
    Field(discriminator="type"),
]

CLIENT_MESSAGE_ADAPTER: TypeAdapter[ClientMessage] = TypeAdapter(ClientMessage)


# ---------------------------------------------------------------------------
# Worker -> Client Events
# ---------------------------------------------------------------------------


class HelloAckEvent(_ProtocolBase):
    type: Literal["hello_ack"] = "hello_ack"
    engine_version: str
    export_disk_free_bytes: int = Field(ge=0)
    scratch_disk_free_bytes: int = Field(ge=0)
    ram_available_bytes: int = Field(ge=0)
    gpu_name: str = ""
    numerics_key: str = ""


class HostStatusEvent(_ProtocolBase):
    type: Literal["host_status"] = "host_status"
    export_disk_free_bytes: int = Field(ge=0)
    scratch_disk_free_bytes: int = Field(ge=0)
    ram_available_bytes: int = Field(ge=0)
    shm_used_bytes: int = Field(default=0, ge=0)
    vram_used_bytes: int = Field(default=0, ge=0)
    timestamp_s: float = 0.0


class StageStartedEvent(_ProtocolBase):
    type: Literal["stage_started"] = "stage_started"
    job_id: str
    stage_id: str
    track_id: str
    estimated_seconds: float | None = None


class StageProgressEvent(_ProtocolBase):
    type: Literal["stage_progress"] = "stage_progress"
    job_id: str
    stage_id: str
    track_id: str
    fraction: float = Field(ge=0.0, le=1.0)
    message: str = ""
    eta_seconds: float | None = None
    eta_low_seconds: float | None = None
    eta_high_seconds: float | None = None
    ewma_scale: float | None = None


class StageFinishedEvent(_ProtocolBase):
    type: Literal["stage_finished"] = "stage_finished"
    job_id: str
    stage_id: str
    track_id: str
    status: Literal["ok", "failed", "cancelled", "skipped"]
    elapsed_seconds: float = Field(ge=0.0)
    error_code: str | None = None
    error_detail: str = ""


class CandidateResultEvent(_ProtocolBase):
    type: Literal["candidate_result"] = "candidate_result"
    job_id: str
    candidate_id: str
    codec_id: str
    variant_id: str
    recipe_summary: dict[str, Any]
    artifact_bytes: int = Field(ge=0)
    status: Literal["PASS", "NO_PASS", "ABORTED_FUTILE"]
    lb_avg: float
    ratio_avg: float
    alpha_used: float


class ArtifactSealedEvent(_ProtocolBase):
    type: Literal["artifact_sealed"] = "artifact_sealed"
    job_id: str
    artifact_id: str
    codec_id: str
    variant_id: str
    artifact_dir: str
    total_bytes: int = Field(ge=0)
    report_path: str
    verified_manifest_path: str


class ExamStartedEvent(_ProtocolBase):
    type: Literal["exam_started"] = "exam_started"
    request_id: str
    target_kind: Literal["source", "artifact"]
    selected_topics: list[str]
    suite_mode: Literal["dev", "full"]


class ExamFinishedEvent(_ProtocolBase):
    type: Literal["exam_finished"] = "exam_finished"
    request_id: str
    report_card: dict[str, Any]


class JobFinishedEvent(_ProtocolBase):
    type: Literal["job_finished"] = "job_finished"
    job_id: str
    status: Literal["COMPLETE", "PARTIAL", "NO_PASS", "CANCELLED", "FAILED"]
    sealed_artifacts: list[dict[str, Any]] = Field(default_factory=list)
    track_errors: dict[str, str] = Field(default_factory=dict)
    elapsed_seconds: float = Field(ge=0.0)


class ErrorEvent(_ProtocolBase):
    type: Literal["error"] = "error"
    code: str
    message: str
    job_id: str | None = None
    fatal: bool = False


WorkerEvent = Annotated[
    HelloAckEvent | HostStatusEvent | StageStartedEvent | StageProgressEvent | StageFinishedEvent | CandidateResultEvent | ArtifactSealedEvent | ExamStartedEvent | ExamFinishedEvent | JobFinishedEvent | ErrorEvent,
    Field(discriminator="type"),
]

WORKER_EVENT_ADAPTER: TypeAdapter[WorkerEvent] = TypeAdapter(WorkerEvent)

AnyProtocolMessage = (
    HelloRequest
    | HostStatusUpdate
    | StartJobRequest
    | RunExamRequest
    | CancelJobRequest
    | ShutdownRequest
    | HelloAckEvent
    | HostStatusEvent
    | StageStartedEvent
    | StageProgressEvent
    | StageFinishedEvent
    | CandidateResultEvent
    | ArtifactSealedEvent
    | ExamStartedEvent
    | ExamFinishedEvent
    | JobFinishedEvent
    | ErrorEvent
)

ANY_PROTOCOL_ADAPTER: TypeAdapter[AnyProtocolMessage] = TypeAdapter(AnyProtocolMessage)


def parse_exam_target_and_spec(
    target_dict: dict[str, Any],
    spec_dict: dict[str, Any],
) -> tuple[ExamTarget, ExamSpec]:
    """Validate and construct ExamTarget + ExamSpec from a RunExamRequest payload."""
    kind = target_dict.get("kind")
    if kind == "source":
        target: ExamTarget = SourceExamTarget(
            model_fingerprint=str(target_dict.get("model_fingerprint", "")),
            total_bytes=int(target_dict.get("total_bytes", 0)),
        )
    elif kind == "artifact":
        target = ArtifactExamTarget(
            job_id=str(target_dict.get("job_id", "")),
            artifact_id=str(target_dict.get("artifact_id", "")),
            codec_id=str(target_dict.get("codec_id", "")),
            variant_id=str(target_dict.get("variant_id", "")),
            total_bytes=int(target_dict.get("total_bytes", 0)),
            artifact_dir=str(target_dict.get("artifact_dir", "")),
        )
    else:
        raise ValueError(f"Unsupported exam target kind: {kind!r}")

    raw_topics = tuple(str(t) for t in spec_dict.get("selected_topics", ()))
    if not raw_topics:
        raise ValueError("ExamSpec.selected_topics must be non-empty")
    for t in raw_topics:
        if t not in VALID_TOPIC_IDS:
            raise ValueError(f"Invalid TopicId in ExamSpec: {t!r}")

    suite_mode = str(spec_dict.get("suite_mode", "dev"))
    if suite_mode not in ("dev", "full"):
        raise ValueError(f"Invalid ExamSpec.suite_mode: {suite_mode!r}")

    topics: tuple[TopicId, ...] = raw_topics  # type: ignore[assignment]
    spec = ExamSpec(selected_topics=topics, suite_mode=suite_mode)  # type: ignore[arg-type]
    return target, spec
