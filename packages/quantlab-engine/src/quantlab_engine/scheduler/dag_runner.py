"""PipelineRunner orchestrating Inspect -> Probe -> Profiler -> Baseline -> DAG Solver -> Gate -> Store."""

from __future__ import annotations

import concurrent.futures
import contextlib
import importlib.metadata
import json
import shutil
import tarfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from quantlab_core.control_kernel import DAGState, PipelineDAGKernel, StageNode
from quantlab_core.gate_kernel import (
    CANONICAL_MMLU_TASKS,
    WeightedAlphaLedger,
    check_block_futility,
    evaluate_gate,
    partition_task_outcomes,
)
from quantlab_core.inspect import inspect_model_dir
from quantlab_core.ir import (
    CandidateResult,
    CandidateView,
    CodecId,
    GateDecision,
    GatePolicy,
    HardwareProfile,
    JobSpec,
    ModelTopology,
    PerItemOutcome,
    PersistenceProfile,
    Report,
    ResourceVector,
    RuntimeCheckResult,
    SealedArtifact,
    VerdictSeverity,
)
from quantlab_core.ports import (
    OptimizationSolver,
    QuantCodec,
    SharedModelAssets,
    ShmBufferHandle,
    StageContext,
    StrategyContext,
    TrackPlan,
    redact_candidate_view,
)
from quantlab_core.protocol import (
    ArtifactSealedEvent,
    CandidateResultEvent,
    StageFinishedEvent,
    StageProgressEvent,
    StageStartedEvent,
)
from quantlab_core.requirements import (
    EwmaTimeCalibrator,
    GeometryProbeResult,
    TimeEstimate,
    VerdictPlanner,
    default_recipe_for_codec,
)

from quantlab_engine.cache import BaselineCache, compute_numerics_key
from quantlab_engine.codecs.registry import discover_codecs
from quantlab_engine.eval_daemon import PersistentEvalDaemon
from quantlab_engine.hardware.microbench import run_geometry_probe
from quantlab_engine.hardware.probe import _is_wsl2, probe_hardware
from quantlab_engine.profiler import UnifiedModelProfiler
from quantlab_engine.scheduler.budget import Budget, BudgetExhaustedError
from quantlab_engine.scheduler.cancel import CancelToken, JobCancelledError
from quantlab_engine.scheduler.export_store import (
    LocalExportStore,
    load_distilled_items_gz,
    purge_unsealed_staging,
)
from quantlab_engine.scheduler.ledger import (
    JobLedger,
    load_job_ledger,
    reconcile_on_resume,
    save_job_ledger,
)
from quantlab_engine.scheduler.stage_proc import (
    E_CANCELLED,
    classify_stage_exception,
    run_with_gpu_oom_retry,
)
from quantlab_engine.solvers import WeightedLadderSolver
from quantlab_engine.suites import load_suite

CODEC_REGISTRY: dict[str, QuantCodec] = discover_codecs()


def detect_hardware_profile(
    *,
    scratch_root: Path = Path("/data"),
    export_root: Path = Path("/export"),
) -> HardwareProfile:
    """Build HardwareProfile from live NVML/PyTorch/psutil/disk probes."""
    raw = probe_hardware()
    cc_str = str(raw.get("gpu_cc", "sm_00")).replace("sm_", "")
    major = int(cc_str[:-1]) if len(cc_str) >= 2 and cc_str[:-1].isdigit() else 0
    minor = int(cc_str[-1]) if len(cc_str) >= 1 and cc_str[-1].isdigit() else 0

    scratch_path = scratch_root if scratch_root.exists() else Path.cwd()
    export_path = export_root if export_root.exists() else Path.cwd()

    try:
        import psutil

        vm = psutil.virtual_memory()
        vm_total = int(vm.total)
        vm_avail = int(vm.available)
    except ImportError:
        vm_total = 0
        vm_avail = 0
    import os

    hw = HardwareProfile(
        gpu_name=str(raw.get("gpu_name", "cpu")),
        gpu_uuid=str(raw.get("nvml_gpu_uuid", "cpu")),
        compute_capability=(major, minor),
        vram_total_bytes=int(raw.get("vram_total_bytes", 0)),
        vram_free_bytes=int(raw.get("vram_free_bytes", 0)),
        ram_total_bytes=int(raw.get("ram_total_bytes", vm_total)),
        ram_available_bytes=int(raw.get("ram_available_bytes", vm_avail)),
        shm_bytes=int(raw.get("shm_total_bytes", 0)),
        scratch_free_bytes=int(shutil.disk_usage(scratch_path).free),
        export_free_bytes=int(shutil.disk_usage(export_path).free),
        logical_cores=int(os.cpu_count() or 2),
        is_wsl2=_is_wsl2(),
        driver_version=str(raw.get("nvml_driver_version", "")),
    )
    return HardwareProfile(
        gpu_name=hw.gpu_name,
        gpu_uuid=hw.gpu_uuid,
        compute_capability=hw.compute_capability,
        vram_total_bytes=hw.vram_total_bytes,
        vram_free_bytes=hw.vram_free_bytes,
        ram_total_bytes=hw.ram_total_bytes,
        ram_available_bytes=hw.ram_available_bytes,
        shm_bytes=hw.shm_bytes,
        scratch_free_bytes=hw.scratch_free_bytes,
        export_free_bytes=hw.export_free_bytes,
        logical_cores=hw.logical_cores,
        is_wsl2=hw.is_wsl2,
        driver_version=hw.driver_version,
        numerics_key=compute_numerics_key(hw),
    )


@dataclass
class JobRunResult:
    """Complete execution output from PipelineRunner.run_job()."""

    job_id: str
    topology: ModelTopology
    assets: SharedModelAssets
    baseline_items: dict[str, list[PerItemOutcome]]
    results: list[CandidateResult] = field(default_factory=list)
    sealed_artifacts: list[SealedArtifact] = field(default_factory=list)
    reports: list[Report] = field(default_factory=list)
    track_errors: dict[str, str] = field(default_factory=dict)
    status: str = "COMPLETE"
    purged_staging: list[str] = field(default_factory=list)
    time_estimate: TimeEstimate | None = None


class PipelineRunner:
    """Executes the full Zero-Waste optimization DAG against PipelineDAGKernel & GateKernel."""

    def __init__(
        self,
        *,
        hardware: HardwareProfile | None = None,
        export_root: Path = Path("/export"),
        scratch_root: Path = Path("/data"),
        solver: OptimizationSolver | None = None,
        codecs: Mapping[CodecId, QuantCodec] | None = None,
        baseline_cache: BaselineCache | None = None,
        daemon: PersistentEvalDaemon | None = None,
        live_host_status: Callable[[], dict[str, int] | None] | None = None,
    ) -> None:
        self.export_root = export_root
        self.scratch_root = scratch_root
        self.hardware = hardware or detect_hardware_profile(
            scratch_root=scratch_root, export_root=export_root
        )
        self.solver = solver or WeightedLadderSolver()
        self.codecs: dict[CodecId, QuantCodec] = dict(codecs or CODEC_REGISTRY)
        self.baseline_cache = baseline_cache if baseline_cache is not None else BaselineCache()
        self.daemon = daemon or PersistentEvalDaemon(self.hardware)
        self.store = LocalExportStore(self.export_root)
        self._live_host_status = live_host_status

    def _get_or_eval_baseline(
        self,
        model_source: str,
        topo: ModelTopology,
        tasks: Sequence[str],
        *,
        limit: int | None = None,
        cancel_token: CancelToken | None = None,
    ) -> dict[str, list[PerItemOutcome]]:
        numerics_key = self.hardware.numerics_key or compute_numerics_key(self.hardware)
        out: dict[str, list[PerItemOutcome]] = {}
        missing: list[str] = []
        is_whole = limit is None
        cached_mmlu_subjects: dict[str, list[PerItemOutcome]] = {}
        uncached_mmlu_subjects: list[str] = []
        reconstruct_mmlu = False

        canonical_mmlu_by_short = {
            s[len("mmlu_") :]: s for s in CANONICAL_MMLU_TASKS
        }

        def _normalize_mmlu_stratum(raw_stratum: str) -> str | None:
            if raw_stratum in canonical_mmlu_by_short.values():
                return raw_stratum
            if raw_stratum.startswith("mmlu_"):
                return raw_stratum
            return canonical_mmlu_by_short.get(raw_stratum)

        def _assemble_mmlu(
            subjects_map: Mapping[str, Sequence[PerItemOutcome]],
        ) -> list[PerItemOutcome]:
            merged: list[PerItemOutcome] = []
            for subj_name, sub_items in sorted(subjects_map.items()):
                for it in sub_items:
                    stratum = _normalize_mmlu_stratum(it.stratum) or subj_name
                    merged.append(
                        PerItemOutcome(
                            task_id="mmlu",
                            doc_id=it.doc_id,
                            prompt_sha256_64=it.prompt_sha256_64,
                            correct=it.correct,
                            chance=it.chance,
                            stratum=stratum,
                        )
                    )
            merged.sort(key=lambda it: (it.stratum, it.doc_id, it.prompt_sha256_64))
            return merged

        for t in tasks:
            if cancel_token is not None:
                cancel_token.check()
            hit = self.baseline_cache.get(topo.behavior_fingerprint, numerics_key, t) if is_whole else None
            if hit is not None:
                out[t] = hit
                continue
            if is_whole and t == "mmlu":
                for subj in CANONICAL_MMLU_TASKS:
                    sub_hit = self.baseline_cache.get(topo.behavior_fingerprint, numerics_key, subj)
                    if sub_hit is not None:
                        cached_mmlu_subjects[subj] = sub_hit
                if cached_mmlu_subjects:
                    uncached_mmlu_subjects = [
                        s for s in CANONICAL_MMLU_TASKS if s not in cached_mmlu_subjects
                    ]
                    if not uncached_mmlu_subjects:
                        assembled = _assemble_mmlu(cached_mmlu_subjects)
                        out["mmlu"] = assembled
                        self.baseline_cache.put(
                            topo.behavior_fingerprint,
                            numerics_key,
                            "mmlu",
                            assembled,
                            is_whole_task=True,
                        )
                    else:
                        reconstruct_mmlu = True
                        for subj in uncached_mmlu_subjects:
                            if subj not in missing:
                                missing.append(subj)
                    continue
            if t not in missing:
                missing.append(t)

        if missing:
            orig_offload = float(getattr(self.daemon, "extra_cpu_offload_fraction", 0.0))

            def _eval_base(widen_offload: bool) -> dict[str, list[PerItemOutcome]]:
                if widen_offload:
                    self.daemon.extra_cpu_offload_fraction = min(1.0, orig_offload + 0.20)
                else:
                    self.daemon.extra_cpu_offload_fraction = orig_offload
                try:
                    return self.daemon.evaluate_baseline(model_source, topo, missing, limit=limit)
                finally:
                    self.daemon.extra_cpu_offload_fraction = orig_offload

            evaluated = run_with_gpu_oom_retry(_eval_base, max_retries=1, cancel_token=cancel_token)
            uncached_mmlu_set = set(uncached_mmlu_subjects)
            requested_tasks_set = set(tasks)

            if reconstruct_mmlu:
                for subj in uncached_mmlu_subjects:
                    if subj in evaluated:
                        cached_mmlu_subjects[subj] = evaluated[subj]
                        self.baseline_cache.put(
                            topo.behavior_fingerprint,
                            numerics_key,
                            subj,
                            evaluated[subj],
                            is_whole_task=True,
                        )
                if "mmlu" in evaluated:
                    by_stratum: dict[str, list[PerItemOutcome]] = {}
                    for it in evaluated["mmlu"]:
                        norm_s = _normalize_mmlu_stratum(it.stratum)
                        if norm_s is not None:
                            by_stratum.setdefault(norm_s, []).append(it)
                    for subj, items in by_stratum.items():
                        if subj not in cached_mmlu_subjects:
                            cached_mmlu_subjects[subj] = items
                            self.baseline_cache.put(
                                topo.behavior_fingerprint,
                                numerics_key,
                                subj,
                                [
                                    PerItemOutcome(
                                        task_id=subj,
                                        doc_id=it.doc_id,
                                        prompt_sha256_64=it.prompt_sha256_64,
                                        correct=it.correct,
                                        chance=it.chance,
                                        stratum=subj,
                                    )
                                    for it in items
                                ],
                                is_whole_task=True,
                            )
                assembled = _assemble_mmlu(cached_mmlu_subjects)
                out["mmlu"] = assembled
                self.baseline_cache.put(
                    topo.behavior_fingerprint,
                    numerics_key,
                    "mmlu",
                    assembled,
                    is_whole_task=True,
                )

            for tname, outcomes in evaluated.items():
                if reconstruct_mmlu and (tname == "mmlu" or (tname in uncached_mmlu_set and tname not in requested_tasks_set)):
                    continue
                out[tname] = outcomes
                self.baseline_cache.put(
                    topo.behavior_fingerprint,
                    numerics_key,
                    tname,
                    outcomes,
                    is_whole_task=is_whole,
                )
                if tname == "mmlu" and is_whole:
                    by_stratum_full: dict[str, list[PerItemOutcome]] = {}
                    for it in outcomes:
                        norm_s = _normalize_mmlu_stratum(it.stratum)
                        if norm_s is not None:
                            by_stratum_full.setdefault(norm_s, []).append(
                                PerItemOutcome(
                                    task_id=norm_s,
                                    doc_id=it.doc_id,
                                    prompt_sha256_64=it.prompt_sha256_64,
                                    correct=it.correct,
                                    chance=it.chance,
                                    stratum=norm_s,
                                )
                            )
                    for subj, sub_items in by_stratum_full.items():
                        self.baseline_cache.put(
                            topo.behavior_fingerprint,
                            numerics_key,
                            subj,
                            sub_items,
                            is_whole_task=True,
                        )
        return out

    def run_job(
        self,
        job: JobSpec,
        gate_policy: GatePolicy,
        *,
        limit_per_task: int | None = None,
        force_digest_handle: bool = False,
        resamples: int | None = None,
        enable_runtime_check: bool = True,
        resume: bool = False,
        cancel_token: CancelToken | None = None,
        budget: Budget | None = None,
        event_callback: Callable[[Any], None] | None = None,
        run_probe: bool = False,
        extra_cpu_stages: Sequence[tuple[StageNode, Callable[[], None]]] | None = None,
    ) -> JobRunResult:
        gate_policy.validate()
        job_export_dir = self.export_root / job.job_id

        def _emit(ev: Any) -> None:
            if event_callback is not None:
                event_callback(ev)

        purged_paths: list[Path]
        recovered_sealed: dict[str, dict[str, Any]] = {}
        prior_ledger: JobLedger | None = None
        if resume:
            purged_paths, recovered_sealed = reconcile_on_resume(job_export_dir)
            prior_ledger = load_job_ledger(job_export_dir)
        else:
            purged_paths = purge_unsealed_staging(job_export_dir)

        from quantlab_engine.codecs.base_helpers import resolve_model_source_dir

        model_dir = resolve_model_source_dir(job.model_source, self.scratch_root)
        topo = inspect_model_dir(model_dir)
        suite = load_suite(job.suite, user_topics=gate_policy.user_topics)
        suite_tasks = tuple(job.extra.get("tasks_override", suite.tasks))
        eff_limit = limit_per_task if limit_per_task is not None else suite.dev_limit_per_task

        probe_res: GeometryProbeResult | None = None
        if run_probe:
            probe_t0 = time.monotonic()
            _emit(StageStartedEvent(job_id=job.job_id, stage_id="probe.geometry", track_id="shared", estimated_seconds=15.0))
            probe_res = run_geometry_probe(
                topo,
                self.hardware,
                extended=("gsm8k" in suite_tasks),
                cache_dir=self.scratch_root / "probe_cache",
            )
            _emit(
                StageFinishedEvent(
                    job_id=job.job_id,
                    stage_id="probe.geometry",
                    track_id="shared",
                    status="ok",
                    elapsed_seconds=round(time.monotonic() - probe_t0, 3),
                )
            )

        planner = VerdictPlanner()
        preflight = planner.plan(
            topo,
            self.hardware,
            job.codecs,
            persistence=job.persistence,
            suite=job.suite,
            user_topics=gate_policy.user_topics,
            codecs=self.codecs,
            probe=probe_res,
        )
        if preflight.severity == VerdictSeverity.RED and not job.test_mode:
            raise RuntimeError(
                "Hardware/5D preflight RED; refusing unsafe local run: "
                + "; ".join(preflight.reasons)
            )
        time_est: TimeEstimate | None = preflight.time_estimate
        ewma = (
            EwmaTimeCalibrator.from_dict(prior_ledger.ewma_state)
            if prior_ledger is not None and prior_ledger.ewma_state
            else EwmaTimeCalibrator()
        )
        ledger = prior_ledger or JobLedger(
            job_id=job.job_id,
            model_source=job.model_source,
            suite=job.suite,
        )
        ledger.status = "RUNNING"
        for cid, sinfo in recovered_sealed.items():
            if cid not in ledger.completed_tracks:
                ledger.completed_tracks.append(cid)
            ledger.sealed_artifacts[cid] = sinfo
        save_job_ledger(job_export_dir, ledger)

        if cancel_token is not None:
            cancel_token.check()

        # 1. Single-pass UnifiedModelProfiler (cached under /data/profiler_cache)
        prof_pred = (time_est.stage_breakdown_s.get("profiler", 30.0) if time_est else 30.0)
        _emit(
            StageStartedEvent(
                job_id=job.job_id,
                stage_id="profiler.unified",
                track_id="shared",
                estimated_seconds=prof_pred,
            )
        )
        t_prof = time.monotonic()
        profiler = UnifiedModelProfiler(
            self.scratch_root / "profiler_cache", data_dir=self.scratch_root
        )
        raw_llama_tok = job.extra.get("llama_tokenizer_gguf")
        llama_tok_path = Path(str(raw_llama_tok)) if raw_llama_tok else None
        assets = profiler.profile(
            model_dir,
            topo,
            self.hardware,
            data_dir=self.scratch_root,
            calib_texts=job.extra.get("calib_texts"),
            calib_id_override=job.extra.get("calib_id"),
            llama_tokenizer_gguf=llama_tok_path,
            test_mode=job.test_mode,
        )
        prof_actual = max(0.05, time.monotonic() - t_prof)
        if eff_limit is None and prof_pred > 0:
            ewma.observe("profiler", prof_actual, prof_pred)
        _emit(
            StageFinishedEvent(
                job_id=job.job_id,
                stage_id="profiler.unified",
                track_id="shared",
                status="ok",
                elapsed_seconds=round(prof_actual, 3),
            )
        )

        if cancel_token is not None:
            cancel_token.check()

        # 2. Baseline evaluation (reuses BaselineCache when limit is None)
        base_pred = (time_est.stage_breakdown_s.get("baseline", 60.0) if time_est else 60.0)
        _emit(
            StageStartedEvent(
                job_id=job.job_id,
                stage_id="baseline.eval",
                track_id="shared",
                estimated_seconds=base_pred,
            )
        )
        t_base = time.monotonic()
        baseline_items = self._get_or_eval_baseline(
            str(model_dir),
            topo,
            suite_tasks,
            limit=eff_limit,
            cancel_token=cancel_token,
        )
        base_actual = max(0.05, time.monotonic() - t_base)
        if eff_limit is None and base_pred > 0 and base_actual > 1.0:
            ewma.observe("baseline", base_actual, base_pred)
        ledger.ewma_state = ewma.to_dict()
        save_job_ledger(job_export_dir, ledger)
        _emit(
            StageFinishedEvent(
                job_id=job.job_id,
                stage_id="baseline.eval",
                track_id="shared",
                status="ok",
                elapsed_seconds=round(base_actual, 3),
            )
        )

        # 3. Redacted StrategyContext (Invariant 2: zero gated task/topic scores)
        strat_ctx_base = StrategyContext(
            job=job,
            topology=topo,
            profile=self.hardware,
            gate=gate_policy,
            baseline_summary={
                "suite": suite.name,
                "informative_tasks": list(suite_tasks),
                "user_topics": list(gate_policy.user_topics),
            },
            planned_budget={},
        )
        solver_limit_s = float(self.solver.time_budget_s(strat_ctx_base))
        strat_ctx = StrategyContext(
            job=job,
            topology=topo,
            profile=self.hardware,
            gate=gate_policy,
            baseline_summary=strat_ctx_base.baseline_summary,
            planned_budget={"limit_s": solver_limit_s},
        )
        tracks = self.solver.plan_tracks(strat_ctx, self.codecs)
        track_map = {t.codec_id: t for t in tracks}

        # 4. Schedule tracks through pure functional PipelineDAGKernel (unclamped 5D resources, F-10)
        t0 = time.monotonic()
        eff_budget = budget or Budget(
            limit_s=solver_limit_s,
            finalize_s=30.0,
            t0=t0,
        )
        dag_nodes = {}
        for tp in tracks:
            codec_obj = self.codecs[tp.codec_id]
            est_list = codec_obj.plan_resources(
                topo, default_recipe_for_codec(tp.codec_id), self.hardware, job.persistence
            )
            est_vec = est_list[0].resources if est_list else ResourceVector(0, 0, 0, 0, 1)
            dag_nodes[f"track:{tp.codec_id}"] = StageNode(
                stage_id=f"track:{tp.codec_id}",
                track_id=tp.codec_id,
                resources=ResourceVector(
                    vram_bytes=max(0, est_vec.vram_bytes),
                    ram_plus_shm_bytes=max(0, est_vec.ram_plus_shm_bytes),
                    scratch_disk_bytes=max(0, est_vec.scratch_disk_bytes),
                    export_disk_bytes=max(0, est_vec.export_disk_bytes),
                    gpu_tokens=max(1, est_vec.gpu_tokens) if est_vec.gpu_tokens else 1,
                ),
            )

        state_lock = threading.Lock()
        async_stage_fns: dict[str, Callable[[], None]] = {}
        if extra_cpu_stages:
            for cpu_node, cpu_fn in extra_cpu_stages:
                if cpu_node.resources.gpu_tokens != 0:
                    raise ValueError(
                        f"extra_cpu_stages node '{cpu_node.stage_id}' must declare gpu_tokens=0"
                    )
                dag_nodes[cpu_node.stage_id] = cpu_node
                async_stage_fns[cpu_node.stage_id] = cpu_fn

        dag_state = DAGState(
            nodes=dag_nodes,
            capacity=self.hardware.capacity_vector(),
            t0_s=eff_budget.t0,
            limit_s=eff_budget.limit_s,
            finalize_s=eff_budget.finalize_s,
        )

        job_res = JobRunResult(
            job_id=job.job_id,
            topology=topo,
            assets=assets,
            baseline_items=baseline_items,
            purged_staging=[str(p) for p in purged_paths],
            time_estimate=time_est,
        )

        # Recover already-sealed tracks cleanly when resuming
        for cid, sinfo in recovered_sealed.items():
            sid = f"track:{cid}"
            if sid in dag_state.nodes:
                dag_state = PipelineDAGKernel.complete_stage(
                    DAGState(
                        nodes=dag_state.nodes,
                        active=dag_state.active | {sid},
                        completed=dag_state.completed,
                        failed_tracks=dag_state.failed_tracks,
                        capacity=dag_state.capacity,
                        t0_s=dag_state.t0_s,
                        limit_s=dag_state.limit_s,
                        finalize_s=dag_state.finalize_s,
                    ),
                    sid,
                )
                job_res.sealed_artifacts.append(
                    SealedArtifact(
                        artifact_id=str(sinfo.get("artifact_id", cid)),
                        job_id=job.job_id,
                        codec_id=cid,
                        variant_id=str(sinfo.get("variant_id", "")),
                        artifact_dir=str(sinfo.get("artifact_dir", "")),
                        total_bytes=int(sinfo.get("total_bytes", 0)),
                        file_sha256=dict(sinfo.get("file_sha256", {})),
                        gate_decision=GateDecision(
                            passed=True,
                            status="PASS",
                            alpha_used=0.0,
                            ratio_avg=1.0,
                            lb_avg=1.0,
                            threshold_avg=gate_policy.threshold_avg,
                            task_results=(),
                        ),
                        report_path=str(Path(sinfo["artifact_dir"]) / "report.json"),
                        reproduce_path=str(Path(sinfo["artifact_dir"]) / "REPRODUCE.md"),
                        verified_manifest_path=str(
                            Path(sinfo["artifact_dir"]) / "ARTIFACT_VERIFIED.json"
                        ),
                    )
                )
                _emit(
                    StageFinishedEvent(
                        job_id=job.job_id,
                        stage_id=sid,
                        track_id=cid,
                        status="skipped",
                        elapsed_seconds=0.0,
                    )
                )

        remaining_unscaled_s = sum(
            time_est.stage_breakdown_s.get(f"track:{tp.codec_id}", 60.0)
            for tp in tracks
            if tp.codec_id not in recovered_sealed
        ) if time_est else 0.0

        cancelled = False
        pending_async_cleanup: dict[str, Callable[[], None]] = {}
        in_flight: dict[concurrent.futures.Future[Any], tuple[StageNode, float, float]] = {}

        def _spawn_cpu_stage(pub_node: StageNode, pub_fn: Callable[[], None], cleanup_fn: Callable[[], None]) -> None:
            nonlocal dag_state
            new_nodes = dict(dag_state.nodes)
            new_nodes[pub_node.stage_id] = pub_node
            dag_state = DAGState(
                nodes=new_nodes,
                active=dag_state.active,
                completed=dag_state.completed,
                failed_tracks=dag_state.failed_tracks,
                capacity=dag_state.capacity,
                t0_s=dag_state.t0_s,
                limit_s=dag_state.limit_s,
                finalize_s=dag_state.finalize_s,
            )
            async_stage_fns[pub_node.stage_id] = pub_fn
            pending_async_cleanup[pub_node.stage_id] = cleanup_fn

        with concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="ql-dag") as pool:
            try:
                while (not PipelineDAGKernel.is_done(dag_state)) or in_flight:
                    if cancel_token is not None and cancel_token.is_cancelled:
                        cancelled = True
                        break

                    if not eff_budget.allows_start():
                        if not in_flight:
                            with state_lock:
                                for sid, node in dag_state.nodes.items():
                                    if sid not in dag_state.completed and node.track_id not in dag_state.failed_tracks:
                                        job_res.track_errors[node.track_id] = (
                                            f"{BudgetExhaustedError.__name__}: Wall-clock budget exhausted"
                                        )
                            break
                    else:
                        dag_state, started = PipelineDAGKernel.schedule_ready(dag_state, time.monotonic())
                        if not started and not in_flight:
                            with state_lock:
                                for sid, node in dag_state.nodes.items():
                                    if sid not in dag_state.completed and node.track_id not in dag_state.failed_tracks:
                                        job_res.track_errors.setdefault(
                                            node.track_id,
                                            "E_RESOURCE_CAPACITY: Stage 5D resource footprint exceeds host capacity",
                                        )
                            break

                        for node in started:
                            codec_id = node.track_id
                            t_stage = time.monotonic()
                            if node.stage_id in async_stage_fns:
                                # True gpu_tokens=0 concurrent CPU/network stage (§6.2)
                                fn = async_stage_fns[node.stage_id]
                                with state_lock:
                                    _emit(
                                        StageStartedEvent(
                                            job_id=job.job_id,
                                            stage_id=node.stage_id,
                                            track_id=codec_id,
                                            estimated_seconds=10.0,
                                        )
                                    )
                                begin_bg = getattr(self.daemon, "begin_background_io", None)
                                end_bg = getattr(self.daemon, "end_background_io", None)
                                if callable(begin_bg):
                                    begin_bg()

                                def _run_cpu_tracked(
                                    _fn: Callable[[], None] = fn,
                                    _end_bg: Any = end_bg,
                                ) -> None:
                                    try:
                                        _fn()
                                    finally:
                                        if callable(_end_bg):
                                            _end_bg()

                                try:
                                    fut = pool.submit(_run_cpu_tracked)
                                except Exception:
                                    if callable(end_bg):
                                        end_bg()
                                    raise
                                # Once submitted, _run_async_pub owns handle cleanup in its finally block
                                pending_async_cleanup.pop(node.stage_id, None)
                                in_flight[fut] = (node, t_stage, 0.0)
                                continue

                            track_pred = (
                                time_est.stage_breakdown_s.get(f"track:{codec_id}", 60.0)
                                if time_est
                                else 60.0
                            )
                            with state_lock:
                                eta_pt, eta_lo, eta_hi = ewma.predict_remaining(remaining_unscaled_s)
                                _emit(
                                    StageStartedEvent(
                                        job_id=job.job_id,
                                        stage_id=node.stage_id,
                                        track_id=codec_id,
                                        estimated_seconds=round(track_pred * ewma.scale, 1),
                                    )
                                )
                                _emit(
                                    StageProgressEvent(
                                        job_id=job.job_id,
                                        stage_id=node.stage_id,
                                        track_id=codec_id,
                                        fraction=0.0,
                                        message=f"Starting {codec_id} track",
                                        eta_seconds=round(eta_pt, 1),
                                        eta_low_seconds=round(eta_lo, 1),
                                        eta_high_seconds=round(eta_hi, 1),
                                        ewma_scale=round(ewma.scale, 4),
                                    )
                                )

                            def _exec_gpu_track(
                                _node: StageNode = node,
                                _cid: str = codec_id,
                            ) -> tuple[StageNode, Callable[[], None], Callable[[], None]] | None:
                                if cancel_token is not None:
                                    cancel_token.check()
                                eff_budget.require_budget(_node.stage_id)
                                return self._execute_track(
                                    job=job,
                                    topo=topo,
                                    assets=assets,
                                    suite_tasks=suite_tasks,
                                    baseline_items=baseline_items,
                                    gate_policy=gate_policy,
                                    strat_ctx=strat_ctx,
                                    track=track_map[_cid],
                                    codec=self.codecs[_cid],
                                    limit_per_task=eff_limit,
                                    force_digest_handle=force_digest_handle,
                                    resamples=resamples,
                                    enable_runtime_check=enable_runtime_check,
                                    job_res=job_res,
                                    cancel_token=cancel_token,
                                    budget=eff_budget,
                                    event_callback=_emit,
                                    state_lock=state_lock,
                                    allow_async_publish=(
                                        len(tracks) > 1 or bool(extra_cpu_stages)
                                    ),
                                )

                            fut = pool.submit(_exec_gpu_track)
                            in_flight[fut] = (node, t_stage, track_pred)

                    if not in_flight:
                        continue

                    done_futs, _ = concurrent.futures.wait(
                        in_flight.keys(),
                        return_when=concurrent.futures.FIRST_COMPLETED,
                    )
                    for fut in done_futs:
                        node, t_stage, track_pred = in_flight.pop(fut)
                        codec_id = node.track_id
                        is_cpu_stage = node.stage_id in async_stage_fns
                        pending_async_cleanup.pop(node.stage_id, None)
                        try:
                            stage_ret = fut.result()
                            dag_state = PipelineDAGKernel.complete_stage(dag_state, node.stage_id)
                            stage_actual = max(0.05, time.monotonic() - t_stage)
                            with state_lock:
                                if not is_cpu_stage:
                                    if eff_limit is None and track_pred > 0:
                                        ewma.observe(f"track:{codec_id}", stage_actual, track_pred)
                                    remaining_unscaled_s = max(0.0, remaining_unscaled_s - track_pred)
                                    if stage_ret is None and codec_id not in ledger.completed_tracks:
                                        ledger.completed_tracks.append(codec_id)
                                elif node.stage_id.startswith("publish:") and codec_id not in ledger.completed_tracks:
                                    ledger.completed_tracks.append(codec_id)
                                for art in job_res.sealed_artifacts:
                                    if art.codec_id == codec_id:
                                        ledger.sealed_artifacts[codec_id] = {
                                            "artifact_id": art.artifact_id,
                                            "codec_id": art.codec_id,
                                            "variant_id": art.variant_id,
                                            "artifact_dir": art.artifact_dir,
                                            "total_bytes": art.total_bytes,
                                        }
                                ledger.ewma_state = ewma.to_dict()
                                save_job_ledger(job_export_dir, ledger)
                                _emit(
                                    StageFinishedEvent(
                                        job_id=job.job_id,
                                        stage_id=node.stage_id,
                                        track_id=codec_id,
                                        status="ok",
                                        elapsed_seconds=round(stage_actual, 3),
                                    )
                                )
                            if not is_cpu_stage and stage_ret is not None:
                                pub_node, pub_fn, cleanup_fn = stage_ret
                                _spawn_cpu_stage(pub_node, pub_fn, cleanup_fn)
                        except JobCancelledError as exc:
                            cancelled = True
                            dag_state = PipelineDAGKernel.fail_stage(dag_state, node.stage_id)
                            with state_lock:
                                job_res.track_errors[codec_id] = f"{type(exc).__name__}: {exc}"
                                _emit(
                                    StageFinishedEvent(
                                        job_id=job.job_id,
                                        stage_id=node.stage_id,
                                        track_id=codec_id,
                                        status="cancelled",
                                        elapsed_seconds=round(time.monotonic() - t_stage, 3),
                                        error_code=E_CANCELLED,
                                        error_detail=str(exc),
                                    )
                                )
                        except Exception as exc:  # noqa: BLE001 - track isolation boundary captures failures per codec track
                            err_code = classify_stage_exception(exc)
                            dag_state = PipelineDAGKernel.fail_stage(dag_state, node.stage_id)
                            with state_lock:
                                job_res.track_errors[codec_id] = f"{type(exc).__name__}: {exc}"
                                ledger.failed_tracks[codec_id] = f"{err_code}: {exc}"
                                save_job_ledger(job_export_dir, ledger)
                                _emit(
                                    StageFinishedEvent(
                                        job_id=job.job_id,
                                        stage_id=node.stage_id,
                                        track_id=codec_id,
                                        status="failed",
                                        elapsed_seconds=round(time.monotonic() - t_stage, 3),
                                        error_code=err_code,
                                        error_detail=str(exc),
                                    )
                                )
            finally:
                # Drain any remaining in-flight futures and reclaim any unstarted async /dev/shm handles
                for fut in list(in_flight.keys()):
                    with contextlib.suppress(Exception):
                        ret = fut.result()
                        if isinstance(ret, tuple) and len(ret) == 3 and callable(ret[2]):
                            ret[2]()
                for cleanup_fn in list(pending_async_cleanup.values()):
                    with contextlib.suppress(Exception):
                        cleanup_fn()
                pending_async_cleanup.clear()

        if cancelled or (cancel_token is not None and cancel_token.is_cancelled):
            job_res.status = "CANCELLED"
        elif job_res.track_errors and job_res.sealed_artifacts:
            job_res.status = "PARTIAL"
        elif job_res.track_errors and not job_res.sealed_artifacts:
            job_res.status = "FAILED"
        elif job.publish and not job_res.sealed_artifacts:
            job_res.status = "NO_PASS"
        else:
            job_res.status = "COMPLETE"

        ledger.status = job_res.status
        ledger.ewma_state = ewma.to_dict()
        save_job_ledger(job_export_dir, ledger)

        self.solver.on_job_finished(strat_ctx, job_res.results)
        return job_res

    def _execute_track(
        self,
        *,
        job: JobSpec,
        topo: ModelTopology,
        assets: SharedModelAssets,
        suite_tasks: tuple[str, ...],
        baseline_items: dict[str, list[PerItemOutcome]],
        gate_policy: GatePolicy,
        strat_ctx: StrategyContext,
        track: TrackPlan,
        codec: QuantCodec,
        limit_per_task: int | None,
        force_digest_handle: bool,
        resamples: int | None,
        enable_runtime_check: bool,
        job_res: JobRunResult,
        cancel_token: CancelToken | None = None,
        budget: Budget | None = None,
        event_callback: Callable[[Any], None] | None = None,
        state_lock: threading.Lock | None = None,
        allow_async_publish: bool = False,
    ) -> tuple[StageNode, Callable[[], None], Callable[[], None]] | None:
        ledger = WeightedAlphaLedger(
            track.alpha_schedule, familywise_confidence=gate_policy.familywise_confidence
        )
        history: list[CandidateView] = []
        work_root = Path("/tmp/quantlab") if Path("/tmp/quantlab").exists() else self.scratch_root
        lock = state_lock or threading.Lock()

        for step in range(track.max_candidates):
            if cancel_token is not None:
                cancel_token.check()
            if budget is not None:
                budget.require_budget(f"track:{track.codec_id}:cand-{step + 1}")
            if ledger.remaining_draws <= 0:
                break
            recipe = self.solver.synthesize_next_candidate(strat_ctx, track, codec, assets, history)
            if recipe is None:
                break
            recipe.validate(test_mode=job.test_mode)

            alpha_j = ledger.next_alpha()
            cand_id = f"{track.codec_id}-{step + 1}-{uuid.uuid4().hex[:6]}"
            # Dynamically switch to DigestVerifiedRecipeHandle if live HostStatus RAM drops (F-22)
            dyn_force_digest = force_digest_handle
            if not dyn_force_digest and self._live_host_status is not None:
                hs = self._live_host_status()
                if hs and "ram_available_bytes" in hs:
                    live_ram = int(hs["ram_available_bytes"])
                    est_cand = max(64 * 1024**2, int(topo.param_count * 0.7))
                    eval_est = max(256 * 1024**2, int(topo.checkpoint_bytes * 0.6))
                    if live_ram < est_cand + eval_est + int(1.8 * 1024**3):
                        dyn_force_digest = True

            def _futility_cb(
                _idx: int, label: str, collected: dict[str, list[PerItemOutcome]]
            ) -> bool:
                if cancel_token is not None:
                    cancel_token.check()
                if gate_policy.floor_task is None:
                    return False
                # Check futility across the target task or all accumulated tasks in a cumulative block
                check_tasks = [label] if label in collected else list(suite_tasks)
                for tname in check_tasks:
                    b_list = baseline_items.get(tname, ())
                    c_list = collected.get(tname, ())
                    if not b_list or not c_list:
                        continue
                    c_map = {(it.doc_id, it.prompt_sha256_64): it for it in c_list}
                    aligned_b = [b for b in b_list if (b.doc_id, b.prompt_sha256_64) in c_map]
                    aligned_c = [c_map[(b.doc_id, b.prompt_sha256_64)] for b in aligned_b]
                    if len(aligned_b) < 30:
                        continue
                    part = partition_task_outcomes(aligned_b, task_id=tname)
                    sc_set = set(part.all_scoring_indices)
                    scored_pairs = [
                        (aligned_b[i].correct, aligned_c[i].correct)
                        for i in range(len(aligned_b))
                        if i in sc_set or len(aligned_b) == len(c_list)
                    ]
                    if len(scored_pairs) < 20:
                        continue
                    futile, _ = check_block_futility(
                        [p[0] for p in scored_pairs],
                        [p[1] for p in scored_pairs],
                        floor=gate_policy.floor_task,
                    )
                    if futile:
                        return True
                return False

            # Scope E_GPU_OOM offload-widening retry (+0.20 offload, force_digest_handle=True,
            # never shrinking candidate batch schedule) strictly to this single candidate (§6.2).
            orig_offload = float(getattr(self.daemon, "extra_cpu_offload_fraction", 0.0))

            def _run_candidate_attempt(
                widen_offload: bool,
                *,
                _orig_offload: float = orig_offload,
                _cand_id: str = cand_id,
                _dyn_force_digest: bool = dyn_force_digest,
                _recipe: Any = recipe,
            ) -> tuple[
                StageContext,
                Any,
                tuple[Any, ...],
                dict[str, list[PerItemOutcome]],
                str | None,
            ]:
                if widen_offload:
                    self.daemon.extra_cpu_offload_fraction = min(1.0, _orig_offload + 0.20)
                else:
                    self.daemon.extra_cpu_offload_fraction = _orig_offload
                attempt_ctx = StageContext(
                    job_id=job.job_id,
                    candidate_id=_cand_id,
                    work_dir=work_root / job.job_id / _cand_id,
                    source_dir=Path(topo.source_path),
                    hardware=self.hardware,
                    persistence=job.persistence,
                    test_mode=job.test_mode,
                    metadata={
                        "topology": topo,
                        "force_digest_handle": _dyn_force_digest or widen_offload,
                        "data_dir": self.scratch_root,
                        "cancel_token": cancel_token,
                        **job.extra,
                    },
                )
                attempt_handle: Any = None
                try:
                    attempt_handle = codec.quantize(_recipe, assets, job.persistence, attempt_ctx)
                    if cancel_token is not None:
                        cancel_token.check()
                    attempt_screens = tuple(codec.run_cheap_screens(attempt_handle, assets, attempt_ctx))
                    attempt_items, attempt_aborted = self.daemon.evaluate_candidate(
                        codec,
                        attempt_handle,
                        topo,
                        suite_tasks,
                        baseline_items,
                        futility_callback=_futility_cb,
                        limit=limit_per_task,
                    )
                    return attempt_ctx, attempt_handle, attempt_screens, attempt_items, attempt_aborted
                except BaseException:
                    if attempt_handle is not None:
                        if hasattr(codec, "release_quantized"):
                            codec.release_quantized(attempt_handle)
                        if isinstance(attempt_handle, ShmBufferHandle) and attempt_handle.shm_dir.exists():
                            shutil.rmtree(attempt_handle.shm_dir, ignore_errors=True)
                    if attempt_ctx.work_dir.exists():
                        shutil.rmtree(attempt_ctx.work_dir, ignore_errors=True)
                    raise
                finally:
                    self.daemon.extra_cpu_offload_fraction = _orig_offload

            stage_ctx, handle, screens, cand_items, aborted_after = run_with_gpu_oom_retry(
                _run_candidate_attempt, max_retries=1, cancel_token=cancel_token
            )
            ownership_transferred = False
            try:
                decision: GateDecision = evaluate_gate(
                    recipe=recipe,
                    policy=gate_policy,
                    alpha_used=alpha_j,
                    baseline_items=baseline_items,
                    candidate_items=cand_items,
                    suite_tasks=suite_tasks,
                    aborted_after=aborted_after,
                    resamples=resamples,
                )

                est_bytes = (
                    handle.total_bytes
                    if isinstance(handle, ShmBufferHandle)
                    else getattr(handle, "estimated_bytes", 0)
                )
                handle_kind = (
                    "shm_buffer"
                    if isinstance(handle, ShmBufferHandle)
                    else "digest_verified_recipe"
                    if hasattr(handle, "per_tensor_compressed_sha256")
                    else "path"
                )
                cand_res = CandidateResult(
                    candidate_id=cand_id,
                    codec_id=track.codec_id,
                    variant_id=recipe.variant_id,
                    recipe=recipe,
                    handle_kind=handle_kind,  # type: ignore[arg-type]
                    artifact_bytes=est_bytes,
                    artifact_paths=(),
                    screens=screens,
                    kld=next((s.value for s in screens if "kld" in s.kind), None),
                    ppl=next((s.value for s in screens if "ppl" in s.kind), None),
                    gate_decision=decision,
                )
                history.append(redact_candidate_view(cand_res))

                if event_callback is not None:
                    with lock:
                        event_callback(
                            CandidateResultEvent(
                                job_id=job.job_id,
                                candidate_id=cand_id,
                                codec_id=track.codec_id,
                                variant_id=recipe.variant_id,
                                recipe_summary={
                                    "global_defaults": recipe.global_defaults,
                                    "rationale": recipe.rationale,
                                },
                                artifact_bytes=est_bytes,
                                status=decision.status,
                                lb_avg=decision.lb_avg,
                                ratio_avg=decision.ratio_avg,
                                alpha_used=decision.alpha_used,
                            )
                        )

                if decision.passed and job.publish:
                    art_id = f"{track.codec_id}-{recipe.variant_id.replace('+', '_')}"

                    def _finalize_publish(
                        _handle: Any = handle,
                        _cand_res: CandidateResult = cand_res,
                        _cand_items: dict[str, list[PerItemOutcome]] = cand_items,
                        _recipe: Any = recipe,
                        _alpha_j: float = alpha_j,
                        _stage_ctx: StageContext = stage_ctx,
                        _art_id: str = art_id,
                        _decision: GateDecision = decision,
                        _pre_rt: RuntimeCheckResult | None = None,
                        _base_offload: float = orig_offload,
                    ) -> None:
                        rt_box: list[RuntimeCheckResult] = []
                        if _pre_rt is not None:
                            rt_box.append(_pre_rt)
                            rt_fn: Callable[[Path], RuntimeCheckResult] | None = (
                                (lambda _d, _r=_pre_rt: _r) if enable_runtime_check else None
                            )
                        elif enable_runtime_check:
                            def _verify_staged(
                                stage_dir: Path,
                                _ctx: StageContext = _stage_ctx,
                                _off: float = _base_offload,
                            ) -> RuntimeCheckResult:
                                def _run_rt(widen_offload: bool) -> RuntimeCheckResult:
                                    self.daemon.extra_cpu_offload_fraction = (
                                        min(1.0, _off + 0.20) if widen_offload else _off
                                    )
                                    try:
                                        return codec.verify_runtime(stage_dir, self.hardware, _ctx)
                                    finally:
                                        self.daemon.extra_cpu_offload_fraction = _off

                                rt_res = run_with_gpu_oom_retry(
                                    _run_rt, max_retries=1, cancel_token=cancel_token
                                )
                                rt_box.append(rt_res)
                                return rt_res

                            rt_fn = _verify_staged
                        else:
                            rt_fn = None

                        rep_extra: dict[str, Any] = {"suite": job.suite}
                        if job.extra.get("calib_metadata"):
                            rep_extra["calibration"] = dict(job.extra["calib_metadata"])
                        sealed, report = self.store.publish(
                            job_id=job.job_id,
                            artifact_id=_art_id,
                            topology=topo,
                            codec=codec,
                            candidate=_handle,
                            recipe=_recipe,
                            gate_policy=gate_policy,
                            alpha_used=_alpha_j,
                            baseline_items=baseline_items,
                            candidate_items=_cand_items,
                            suite_tasks=suite_tasks,
                            ctx=_stage_ctx,
                            runtime_check_fn=rt_fn,
                            report_extra=rep_extra,
                        )
                        final_cand = _cand_res
                        if rt_box:
                            rt = rt_box[-1]
                            final_cand = CandidateResult(
                                candidate_id=_cand_res.candidate_id,
                                codec_id=_cand_res.codec_id,
                                variant_id=_cand_res.variant_id,
                                recipe=_cand_res.recipe,
                                handle_kind=_cand_res.handle_kind,
                                artifact_bytes=sealed.total_bytes,
                                artifact_paths=tuple(sealed.file_sha256.keys()),
                                screens=_cand_res.screens,
                                kld=_cand_res.kld,
                                ppl=rt.value if "ppl" in rt.metric_name else _cand_res.ppl,
                                gate_decision=_decision,
                                runtime_check=rt,
                            )
                        with lock:
                            job_res.results.append(final_cand)
                            job_res.sealed_artifacts.append(sealed)
                            job_res.reports.append(report)
                            if event_callback is not None:
                                event_callback(
                                    ArtifactSealedEvent(
                                        job_id=job.job_id,
                                        artifact_id=sealed.artifact_id,
                                        codec_id=sealed.codec_id,
                                        variant_id=sealed.variant_id,
                                        artifact_dir=sealed.artifact_dir,
                                        total_bytes=sealed.total_bytes,
                                        report_path=sealed.report_path,
                                        verified_manifest_path=sealed.verified_manifest_path,
                                    )
                                )

                    # Overlap CPU/disk staging & sealing (gpu_tokens=0) with next GPU track when
                    # ShmBufferHandle already holds verified bytes and native Linux has ample /dev/shm
                    # headroom for two concurrent ShmBufferHandles without WSL2 9P ENOMEM pressure (§6.2).
                    if (
                        allow_async_publish
                        and isinstance(handle, ShmBufferHandle)
                        and not self.hardware.is_wsl2
                    ):
                        pre_rt = (
                            codec.verify_runtime(handle.shm_dir, self.hardware, stage_ctx)
                            if enable_runtime_check
                            else None
                        )
                        if pre_rt is not None and not pre_rt.passed:
                            raise RuntimeError(
                                f"Runtime verification failed for {art_id}: {pre_rt.details}"
                            )
                        cap_vec = self.hardware.capacity_vector()
                        pub_ram = min(max(0, handle.total_bytes), max(0, cap_vec.ram_plus_shm_bytes // 2))
                        pub_disk = min(max(0, handle.total_bytes), max(0, cap_vec.export_disk_bytes))
                        pub_node = StageNode(
                            stage_id=f"publish:{track.codec_id}",
                            track_id=track.codec_id,
                            resources=ResourceVector(
                                vram_bytes=0,
                                ram_plus_shm_bytes=pub_ram,
                                scratch_disk_bytes=0,
                                export_disk_bytes=pub_disk,
                                gpu_tokens=0,
                            ),
                            depends_on=(f"track:{track.codec_id}",),
                        )

                        def _cleanup_handle(
                            _h: ShmBufferHandle = handle,
                            _wdir: Path = stage_ctx.work_dir,
                        ) -> None:
                            if hasattr(codec, "release_quantized"):
                                codec.release_quantized(_h)
                            if _h.shm_dir.exists():
                                shutil.rmtree(_h.shm_dir, ignore_errors=True)
                            if _wdir.exists():
                                shutil.rmtree(_wdir, ignore_errors=True)

                        def _run_async_pub(
                            _pre: RuntimeCheckResult | None = pre_rt,
                        ) -> None:
                            try:
                                _finalize_publish(_pre_rt=_pre)
                            finally:
                                _cleanup_handle()

                        ownership_transferred = True
                        return pub_node, _run_async_pub, _cleanup_handle

                    _finalize_publish()
                    break
                else:
                    with lock:
                        job_res.results.append(cand_res)
            finally:
                # Zero-Waste I/O: evict codec RAM caches & reclaim ephemeral /dev/shm immediately (F-13)
                if not ownership_transferred:
                    if hasattr(codec, "release_quantized"):
                        codec.release_quantized(handle)
                    if isinstance(handle, ShmBufferHandle) and handle.shm_dir.exists():
                        shutil.rmtree(handle.shm_dir, ignore_errors=True)
                    if stage_ctx.work_dir.exists():
                        shutil.rmtree(stage_ctx.work_dir, ignore_errors=True)
        return None


def _discover_server_solver() -> OptimizationSolver:
    """Discover ServerParetoKnapsackSolver via quantlab.solvers entry_point (zero direct import)."""
    for ep in importlib.metadata.entry_points(group="quantlab.solvers"):
        if ep.name == "pareto_knapsack":
            solver_cls = ep.load()
            solver: OptimizationSolver = solver_cls()
            return solver
    return WeightedLadderSolver()


def run_server_track(
    codec_id: str,
    spec: Mapping[str, Any],
    model_dir: Path,
    *,
    scratch_root: Path = Path("/data"),
    limit_per_task: int | None = None,
    calib_texts: Sequence[str] | None = None,
    calib_metadata: Mapping[str, Any] | None = None,
    enable_runtime_check: bool = True,
) -> dict[str, Any]:
    """Execute a single codec optimization track inside the Zero-IAM server-worker container.

    Returns an on-disk `payload_path` (never buffering multi-GB GGUF or tarballs in RAM)
    so the server worker can stream directly to GCS via signed-URL `GcsBrokerStore.write_file()`.
    """
    job_id = str(spec.get("job_id") or uuid.uuid4().hex[:12])
    raw_gp = dict(spec.get("gate_policy") or {})
    gate_policy = GatePolicy(
        threshold_avg=float(raw_gp.get("threshold_avg", 0.95)),
        floor_task=float(raw_gp["floor_task"]) if raw_gp.get("floor_task") is not None else 0.90,
        familywise_confidence=float(raw_gp.get("familywise_confidence", 0.95)),
        min_bits_per_weight=max(4.0, float(raw_gp.get("min_bits_per_weight", 4.0))),
        user_topics=tuple(str(t) for t in (raw_gp.get("user_topics") or ())),
        alpha_schedule=tuple(float(a) for a in (raw_gp.get("alpha_schedule") or ())),
        test_mode=False,
        publish=True,
    )
    scratch_base = scratch_root if scratch_root.exists() else model_dir.parent / ".ql_scratch"
    export_root = scratch_base / "server_export" / job_id / codec_id
    export_root.mkdir(parents=True, exist_ok=True)

    suite_name = str(spec.get("suite") or raw_gp.get("suite") or "core-v2")
    job_extra: dict[str, Any] = {}
    if calib_texts:
        job_extra["calib_texts"] = list(calib_texts)
    if calib_metadata:
        job_extra["calib_metadata"] = dict(calib_metadata)
        if calib_metadata.get("opaque_calib_id"):
            job_extra["calib_id"] = str(calib_metadata["opaque_calib_id"])
    if raw_gp.get("tasks_override"):
        job_extra["tasks_override"] = tuple(str(t) for t in raw_gp["tasks_override"])

    eff_limit = limit_per_task
    if eff_limit is None and raw_gp.get("limit_per_task") is not None:
        eff_limit = int(raw_gp["limit_per_task"])

    job_spec = JobSpec(
        job_id=job_id,
        model_source=str(model_dir),
        codecs=(codec_id,),
        persistence=PersistenceProfile.SPOT_RESILIENT,
        suite=suite_name,
        test_mode=False,
        publish=True,
        out_dir=str(export_root),
        extra=job_extra,
    )
    runner = PipelineRunner(
        export_root=export_root,
        scratch_root=scratch_base,
        solver=_discover_server_solver(),
    )
    res = runner.run_job(
        job_spec,
        gate_policy,
        limit_per_task=eff_limit,
        enable_runtime_check=enable_runtime_check,
    )
    if not res.sealed_artifacts:
        raise RuntimeError(
            f"Server track {codec_id!r} produced no gate-passing artifact: {res.track_errors}"
        )

    sealed = res.sealed_artifacts[0]
    art_dir = Path(sealed.artifact_dir)
    win_cand = next(
        (
            r
            for r in res.results
            if r.codec_id == codec_id and r.gate_decision is not None and r.gate_decision.passed
        ),
        res.results[-1],
    )
    items_path = art_dir / "items" / "candidate.jsonl.gz"
    cand_items = load_distilled_items_gz(items_path)
    suite = load_suite(suite_name, user_topics=gate_policy.user_topics)
    suite_tasks = list(job_spec.extra.get("tasks_override", suite.tasks))

    if codec_id == "gguf":
        gguf_files = sorted(art_dir.glob("*.gguf"))
        if not gguf_files:
            raise RuntimeError(f"Sealed GGUF directory {art_dir} contained no .gguf file")
        payload_path = gguf_files[0]
        ext = "gguf"
    else:
        payload_path = export_root / f"{job_id}_{codec_id}.tar.gz"
        with tarfile.open(payload_path, mode="w:gz", compresslevel=1) as tf:
            for fp in sorted(art_dir.rglob("*")):
                if fp.is_file():
                    tf.add(fp, arcname=fp.relative_to(art_dir).as_posix())
        ext = "tar.gz"

    report_body = json.loads(Path(sealed.report_path).read_text(encoding="utf-8"))
    alpha_used = win_cand.gate_decision.alpha_used if win_cand.gate_decision else 0.04
    gate_verification = {
        "recipe": asdict(win_cand.recipe),
        "policy": asdict(gate_policy),
        "baseline_items": {
            t: [asdict(it) for it in items] for t, items in res.baseline_items.items()
        },
        "candidate_items": {
            t: [asdict(it) for it in items] for t, items in cand_items.items()
        },
        "suite_tasks": suite_tasks,
        "alpha_used": alpha_used,
        "runtime_check": asdict(win_cand.runtime_check) if win_cand.runtime_check else None,
    }
    return {
        "payload_path": str(payload_path),
        "total_bytes": int(payload_path.stat().st_size),
        "ext": ext,
        "variant_id": sealed.variant_id,
        "report_body": report_body,
        "gate_verification": gate_verification,
        "artifact_dir": str(art_dir),
        "items_path": str(items_path) if items_path.exists() else None,
        "arch_family": res.topology.arch.arch_family,
        "param_count": int(res.topology.param_count),
        "avg_bpw": round(
            (payload_path.stat().st_size * 8.0) / max(1, int(res.topology.param_count)),
            4,
        ),
        "kld": win_cand.kld,
    }

