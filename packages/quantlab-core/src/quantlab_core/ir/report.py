"""Gate decision records, redacted solver CandidateView, and immutable Report schemas."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Literal

from quantlab_core.ir.exam import TopicId
from quantlab_core.ir.recipe import CodecId, RecipeIR
from quantlab_core.ir.verdict import RuntimeCheckResult, ScreenMeasurement


@dataclass(frozen=True)
class PerItemOutcome:
    """Single item evaluation record kept in RAM for bootstrap and futile pruning."""

    task_id: str
    doc_id: int
    prompt_sha256_64: str
    correct: int
    chance: float = 0.25
    stratum: str = "default"


@dataclass(frozen=True)
class TaskGateResult:
    """Statistical retention result for one suite task or user TopicId slice."""

    task_id: str
    n_qual: int
    n_scoring: int
    baseline_acc: float
    candidate_acc: float
    ratio: float
    lb_ratio: float
    floor: float
    informative: bool
    passed: bool
    small_slice_floor_used: bool = False
    is_user_topic: bool = False


@dataclass(frozen=True)
class GateDecision:
    """Exact statistical verdict produced by GateKernel."""

    passed: bool
    status: Literal["PASS", "NO_PASS", "ABORTED_FUTILE"]
    alpha_used: float
    ratio_avg: float
    lb_avg: float
    threshold_avg: float
    task_results: tuple[TaskGateResult, ...]
    aborted_after: str | None = None
    failure_reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class CandidateView:
    """STRICTLY REDACTED view exposed to OptimizationSolver (Invariant 2).

    Zero gated task/topic scores, lower bounds, aborted_after names, or PASS/FAIL reasons.
    """

    candidate_id: str
    codec_id: CodecId
    variant_id: str
    recipe: RecipeIR
    artifact_bytes: int
    screens: tuple[ScreenMeasurement, ...]
    kld: float | None
    ppl: float | None
    eval_completed: bool


@dataclass(frozen=True)
class CandidateResult:
    """Full internal runner outcome for a candidate (never passed raw to solvers)."""

    candidate_id: str
    codec_id: CodecId
    variant_id: str
    recipe: RecipeIR
    handle_kind: Literal["shm_buffer", "digest_verified_recipe", "path"]
    artifact_bytes: int
    artifact_paths: tuple[str, ...]
    screens: tuple[ScreenMeasurement, ...]
    kld: float | None
    ppl: float | None
    gate_decision: GateDecision
    runtime_check: RuntimeCheckResult | None = None


@dataclass(frozen=True)
class SignatureBlock:
    """Cryptographic attestation block (populated only by server artifact_commit)."""

    alg: Literal["Ed25519"] = "Ed25519"
    key_id: str = ""
    sig: str = ""


@dataclass(frozen=True)
class SealedArtifact:
    """Verified persisted artifact bundle returned by ArtifactStore.publish()."""

    artifact_id: str
    job_id: str
    codec_id: CodecId
    variant_id: str
    artifact_dir: str
    total_bytes: int
    file_sha256: dict[str, str]
    gate_decision: GateDecision
    report_path: str
    reproduce_path: str
    verified_manifest_path: str


@dataclass(frozen=True)
class Report:
    """Sealed immutable artifact quality certificate schema (report.json)."""

    job_id: str
    artifact_id: str
    model_id: str
    model_fingerprint: str
    codec_id: CodecId
    variant_id: str
    recipe_summary: dict[str, Any]
    user_topics: tuple[TopicId, ...]
    gate_policy: dict[str, Any]
    gate_decision: dict[str, Any]
    artifact_bytes: int
    file_sha256: dict[str, str]
    runtime_check: dict[str, Any] | None
    eval_mode: str = "hf-ref-v2"
    attestation_scope: Literal["local_self_reported", "server_attested"] = "local_self_reported"
    reproduce_cmd: str = ""
    report_sha256: str = ""
    signature: SignatureBlock | None = None
    schema_version: str = "2.5"
    warnings: tuple[dict[str, Any], ...] = ()

    def canonical_unsigned_bytes(self) -> bytes:
        """Canonical JSON of unsigned fields used for report_sha256 and Ed25519 certs."""
        payload = asdict(self)
        payload.pop("signature", None)
        payload.pop("report_sha256", None)
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def with_digest(self) -> Report:
        """Return a copy with computed canonical unsigned report_sha256."""
        digest = hashlib.sha256(self.canonical_unsigned_bytes()).hexdigest()
        return Report(
            job_id=self.job_id,
            artifact_id=self.artifact_id,
            model_id=self.model_id,
            model_fingerprint=self.model_fingerprint,
            codec_id=self.codec_id,
            variant_id=self.variant_id,
            recipe_summary=self.recipe_summary,
            user_topics=self.user_topics,
            gate_policy=self.gate_policy,
            gate_decision=self.gate_decision,
            artifact_bytes=self.artifact_bytes,
            file_sha256=self.file_sha256,
            runtime_check=self.runtime_check,
            eval_mode=self.eval_mode,
            attestation_scope=self.attestation_scope,
            reproduce_cmd=self.reproduce_cmd,
            report_sha256=digest,
            signature=self.signature,
            schema_version=self.schema_version,
            warnings=self.warnings,
        )
