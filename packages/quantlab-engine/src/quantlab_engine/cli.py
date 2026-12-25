"""QuantLab Engine CLI entrypoint."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from dataclasses import asdict
from pathlib import Path

from quantlab_engine import __version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="quantlab", description="QuantLab v2.5 execution CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("version", help="Print QuantLab engine version")

    doctor_p = sub.add_parser("doctor", help="Run hardware, CUDA, FP8, and GGUF compatibility checks")
    doctor_p.add_argument("--gpu", action="store_true", help="Run GPU and runtime verification probes")
    doctor_p.add_argument(
        "--out",
        type=Path,
        default=Path("/data/doctor/compat-matrix.md"),
        help="Path to write compatibility matrix report",
    )

    inspect_p = sub.add_parser("inspect", help="Inspect HF checkpoint headers without loading weights")
    inspect_p.add_argument("--model", type=Path, required=True, help="Path to local HF model directory")

    run_p = sub.add_parser("run", help="Run Zero-Waste multi-codec optimization job")
    run_p.add_argument("--model", type=Path, required=True, help="Path to local HF model directory")
    run_p.add_argument("--codecs", default="fp8,gguf,awq", help="Comma-separated codecs")
    run_p.add_argument("--out", type=Path, default=Path("/export"), help="Export root directory")
    run_p.add_argument("--scratch", type=Path, default=Path("/data"), help="Scratch /data root directory")
    run_p.add_argument("--job-id", default=f"job-{uuid.uuid4().hex[:8]}", help="Explicit job ID")
    run_p.add_argument("--suite", default="core-v2", help="Suite name (core-v2, extended-v2, dev-v2)")
    run_p.add_argument("--threshold", type=float, default=0.95, help="Aggregate LB(R) gate threshold T")
    run_p.add_argument("--floor", type=float, default=0.90, help="Per-task/topic LB(r) gate floor F")
    run_p.add_argument("--topics", default="", help="Optional comma-separated TopicIds (Option A)")
    run_p.add_argument("--limit", type=int, default=None, help="Optional per-task item cap (testing only)")
    run_p.add_argument("--resume", action="store_true", help="Purge unsealed .staging-* and resume completed tracks")
    run_p.add_argument("--probe", action="store_true", help="Run 15s live geometry probe before planning")
    run_p.add_argument(
        "--solver",
        choices=("auto", "ladder", "cloud_brain"),
        default="auto",
        help="Optimization solver mode (auto enables CloudBrainSolverProxy when API key+URL are set)",
    )
    run_p.add_argument("--api-url", default=None, help="Optional Cloud-Brain API base URL")
    run_p.add_argument("--api-key", default=None, help="Optional Cloud-Brain API Bearer key")

    probe_p = sub.add_parser("probe", help="Run 15-second live model-geometry hardware probe")
    probe_p.add_argument("--model", type=Path, required=True, help="Path to local HF model directory")
    probe_p.add_argument("--extended", action="store_true", help="Include 10-step decode offload probe")
    probe_p.add_argument("--cache-dir", type=Path, default=Path("/data/probe_cache"), help="Probe cache directory")
    probe_p.add_argument("--out", type=Path, default=None, help="Optional JSON output file")

    plan_p = sub.add_parser("plan", help="Run 5D VerdictPlanner & time model preflight")
    plan_p.add_argument("--model", type=Path, required=True, help="Path to local HF model directory")
    plan_p.add_argument("--codecs", default="fp8,gguf,awq", help="Comma-separated codecs")
    plan_p.add_argument("--suite", default="core-v2", help="Suite name")
    plan_p.add_argument("--topics", default="", help="Optional comma-separated TopicIds")
    plan_p.add_argument("--probe", action="store_true", help="Run 15s live geometry probe")

    serve_p = sub.add_parser("serve-job", help="Run JSONL v2 stdio worker protocol server")
    serve_p.add_argument("--export-root", type=Path, default=Path("/export"), help="Export root directory")
    serve_p.add_argument("--scratch-root", type=Path, default=Path("/data"), help="Scratch /data root directory")
    serve_p.add_argument("--host-status-interval", type=float, default=30.0, help="Periodic host_status interval (s)")
    serve_p.add_argument("--api-url", default=None, help="Optional Cloud-Brain API base URL")
    serve_p.add_argument("--api-key", default=None, help="Optional Cloud-Brain API Bearer key")

    exam_p = sub.add_parser("exam", help="Run unified pre- or post-optimization Topic Exam")
    exam_p.add_argument("--model", type=Path, required=True, help="Path to source HF model directory")
    exam_p.add_argument("--topics", required=True, help="Comma-separated TopicIds")
    exam_p.add_argument("--mode", choices=("dev", "full"), default="dev", help="Preview (dev) or full mode")
    exam_p.add_argument("--artifact", type=Path, default=None, help="Optional quantized artifact directory")
    exam_p.add_argument("--codec", default="", help="Codec ID if --artifact is given")
    exam_p.add_argument("--dev-limit", type=int, default=50, help="Item cap per task in dev preview mode")
    exam_p.add_argument("--batch-size", type=int, default=None, help="Optional batch size override")

    eval_p = sub.add_parser("eval-candidate", help="Evaluate persisted artifact via hf-ref-v2 (REPRODUCE.md)")
    eval_p.add_argument("--model", type=Path, required=True, help="Path to source HF model directory")
    eval_p.add_argument("--artifact", type=Path, required=True, help="Path to quantized artifact directory")
    eval_p.add_argument("--codec", required=True, help="Codec ID (fp8, gguf, awq)")
    eval_p.add_argument("--suite", default="core-v2", help="Suite name")
    eval_p.add_argument("--tasks", default="", help="Optional comma-separated explicit task override")
    eval_p.add_argument("--limit", type=int, default=None, help="Optional item cap per task")
    eval_p.add_argument("--batch-size", type=int, default=None, help="Optional batch size override")

    verify_p = sub.add_parser("verify-cert", help="Offline Ed25519 verification of a sealed report.json")
    verify_p.add_argument("report", type=Path, help="Path to report.json")
    verify_p.add_argument(
        "--pubkey",
        default=None,
        help="Optional Ed25519 public key hex string or file path (defaults to embedded attestation key)",
    )
    verify_p.add_argument(
        "--verify-files",
        action="store_true",
        help="Also recompute and verify SHA-256 of every file listed in file_sha256",
    )
    verify_p.add_argument("--json", action="store_true", help="Emit JSON verification result")

    args = parser.parse_args(argv)
    if args.command == "version":
        print(f"quantlab-engine {__version__}")
        return 0

    if args.command == "doctor":
        from quantlab_engine.hardware.probe import run_doctor

        return run_doctor(gpu=args.gpu, out_path=args.out)

    if args.command == "inspect":
        from quantlab_core.inspect import inspect_model_dir

        topo = inspect_model_dir(args.model)
        payload = asdict(topo)
        payload["tensor_count"] = len(topo.tensors)
        payload.pop("tensors", None)
        print(json.dumps(payload, indent=2, default=str))
        return 0

    if args.command == "run":
        import os

        from quantlab_core.ir import GatePolicy, JobSpec

        from quantlab_engine.scheduler import PipelineRunner
        from quantlab_engine.solvers import CloudBrainSolverProxy, WeightedLadderSolver

        topics = tuple(t.strip() for t in args.topics.split(",") if t.strip())
        codecs = tuple(c.strip() for c in args.codecs.split(",") if c.strip())
        api_url = (args.api_url or os.environ.get("QUANTLAB_API_URL", "")).strip()
        api_key = (args.api_key or os.environ.get("QUANTLAB_API_KEY", "")).strip()
        solver = WeightedLadderSolver()
        if args.solver == "cloud_brain" or (args.solver == "auto" and api_url and api_key):
            if not api_url or not api_key:
                raise SystemExit("--solver cloud_brain requires --api-url/--api-key (or QUANTLAB_API_URL/QUANTLAB_API_KEY)")
            solver = CloudBrainSolverProxy(
                api_base_url=api_url,
                api_key=api_key,
                fallback_solver=solver,
                client_version=__version__,
            )
        runner = PipelineRunner(export_root=args.out, scratch_root=args.scratch, solver=solver)
        job = JobSpec(
            job_id=args.job_id,
            model_source=str(args.model),
            codecs=codecs,
            suite=args.suite,
            out_dir=str(args.out),
        )
        policy = GatePolicy(
            threshold_avg=args.threshold,
            floor_task=args.floor,
            user_topics=topics,
        )
        res = runner.run_job(
            job,
            policy,
            limit_per_task=args.limit,
            resume=args.resume,
            run_probe=args.probe,
        )
        summary = {
            "job_id": res.job_id,
            "status": res.status,
            "sealed_artifacts": [asdict(a) for a in res.sealed_artifacts],
            "track_errors": res.track_errors,
            "purged_staging": res.purged_staging,
        }
        print(json.dumps(summary, indent=2, default=str))
        return 0 if not res.track_errors else 2

    if args.command == "probe":
        from quantlab_core.inspect import inspect_model_dir

        from quantlab_engine.hardware.microbench import run_geometry_probe
        from quantlab_engine.scheduler import detect_hardware_profile

        topo = inspect_model_dir(args.model)
        hw = detect_hardware_profile()
        probe_res = run_geometry_probe(
            topo, hw, extended=args.extended, cache_dir=args.cache_dir
        )
        payload = json.dumps(asdict(probe_res), indent=2, default=str)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(payload, encoding="utf-8")
        print(payload)
        return 0

    if args.command == "plan":
        from quantlab_core.inspect import inspect_model_dir
        from quantlab_core.requirements import VerdictPlanner

        from quantlab_engine.hardware.microbench import run_geometry_probe
        from quantlab_engine.scheduler import CODEC_REGISTRY, detect_hardware_profile

        topo = inspect_model_dir(args.model)
        hw = detect_hardware_profile()
        topics = tuple(t.strip() for t in args.topics.split(",") if t.strip())
        codecs = tuple(c.strip() for c in args.codecs.split(",") if c.strip())
        probe_res = (
            run_geometry_probe(topo, hw, extended=("math_logic" in topics or args.suite == "extended-v2"))
            if args.probe
            else None
        )
        verdict = VerdictPlanner().plan(
            topo,
            hw,
            codecs,
            suite=args.suite,
            user_topics=topics,
            codecs=CODEC_REGISTRY,
            probe=probe_res,
        )
        print(json.dumps(asdict(verdict), indent=2, default=str))
        return 0

    if args.command == "serve-job":
        from quantlab_engine.scheduler.serve_job import serve_stdio

        return serve_stdio(
            export_root=args.export_root,
            scratch_root=args.scratch_root,
            host_status_interval_s=args.host_status_interval,
            api_base_url=args.api_url,
            api_key=args.api_key,
        )

    if args.command == "exam":
        from quantlab_core.inspect import inspect_model_dir
        from quantlab_core.ir import ArtifactExamTarget, ExamSpec, SourceExamTarget

        from quantlab_engine.eval_daemon import ExamRunner, PersistentEvalDaemon
        from quantlab_engine.scheduler import CODEC_REGISTRY, detect_hardware_profile

        topo = inspect_model_dir(args.model)
        hw = detect_hardware_profile()
        daemon = (
            PersistentEvalDaemon(hw, batch_size=args.batch_size)
            if args.batch_size is not None
            else PersistentEvalDaemon(hw)
        )
        runner = ExamRunner(daemon)
        topics = tuple(t.strip() for t in args.topics.split(",") if t.strip())
        spec = ExamSpec(selected_topics=topics, suite_mode=args.mode)  # type: ignore[arg-type]

        if args.artifact is not None:
            if not args.codec or args.codec not in CODEC_REGISTRY:
                raise SystemExit(f"--codec required when --artifact is set (got '{args.codec}')")
            art_bytes = sum(p.stat().st_size for p in args.artifact.rglob("*") if p.is_file())
            target = ArtifactExamTarget(
                job_id="cli-exam",
                artifact_id=args.artifact.name,
                codec_id=args.codec,
                variant_id=args.artifact.name,
                total_bytes=art_bytes,
                artifact_dir=str(args.artifact),
            )
            card = runner.run_exam(
                target=target,
                spec=spec,
                model_source=str(args.model),
                topo=topo,
                codec=CODEC_REGISTRY[args.codec],
                dev_limit=args.dev_limit,
            )
        else:
            target = SourceExamTarget(
                model_fingerprint=topo.behavior_fingerprint,
                total_bytes=topo.checkpoint_bytes,
            )
            card = runner.run_exam(
                target=target,
                spec=spec,
                model_source=str(args.model),
                topo=topo,
                dev_limit=args.dev_limit,
            )
        print(json.dumps(asdict(card), indent=2, default=str))
        return 0

    if args.command == "eval-candidate":
        from quantlab_core.gate_kernel import partition_task_outcomes
        from quantlab_core.inspect import inspect_model_dir

        from quantlab_engine.eval_daemon import PersistentEvalDaemon
        from quantlab_engine.scheduler import CODEC_REGISTRY, detect_hardware_profile
        from quantlab_engine.suites import load_suite

        topo = inspect_model_dir(args.model)
        hw = detect_hardware_profile()
        daemon = (
            PersistentEvalDaemon(hw, batch_size=args.batch_size)
            if args.batch_size is not None
            else PersistentEvalDaemon(hw)
        )
        codec = CODEC_REGISTRY[args.codec]
        tasks = (
            tuple(t.strip() for t in args.tasks.split(",") if t.strip())
            if args.tasks
            else load_suite(args.suite).tasks
        )
        outcomes = daemon.evaluate_artifact_dir(
            args.model, args.artifact, codec, topo, tasks, limit=args.limit
        )
        acc_summary = {}
        for t, items in outcomes.items():
            part = partition_task_outcomes(items, task_id=t)
            sc = [items[i] for i in part.all_scoring_indices]
            acc_summary[t] = {
                "n_items": len(items),
                "acc": round(sum(it.correct for it in items) / max(1, len(items)), 6),
                "n_scoring": len(sc),
                "scoring_acc": round(sum(it.correct for it in sc) / max(1, len(sc)), 6),
            }
        print(json.dumps({"artifact": str(args.artifact), "tasks": acc_summary}, indent=2))
        return 0

    if args.command == "verify-cert":
        from quantlab_core.report import verify_report_file

        pubkey_hex: str | None = None
        if args.pubkey:
            pk_candidate = Path(str(args.pubkey))
            if pk_candidate.is_file():
                pubkey_hex = pk_candidate.read_text(encoding="utf-8").strip()
            else:
                pubkey_hex = str(args.pubkey).strip()

        res = verify_report_file(
            args.report,
            pubkey_hex=pubkey_hex,
            verify_files=bool(args.verify_files),
        )
        if args.json:
            print(json.dumps(asdict(res), indent=2))
        else:
            status = "PASS" if res.valid else "FAIL"
            print(
                f"verify-cert {status} [{res.code}] scope={res.attestation_scope} "
                f"report_sha256={res.report_sha256 or '-'}: {res.reason}"
            )
        return 0 if res.valid else 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
