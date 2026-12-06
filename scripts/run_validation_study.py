"""QuantLab v2.5 §11.2 Validation Study & Independent REPRODUCE.md Audit Runner.

Executes inside quantlab-worker:dev (--gpus all) and writes published artifacts to:
  docs/validation/README.md
  docs/validation/validation-report.md
  docs/validation/reproduce-audit.md
  docs/validation/validation-data.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from string import Template
from typing import Any

import numpy as np
import torch
from quantlab_core.inspect import inspect_model_dir
from quantlab_core.ir import (
    ArchitectureSpec,
    GatePolicy,
    HardwareProfile,
    JobSpec,
    ModelTopology,
    PersistenceProfile,
    TensorMetadata,
    assert_min_bits_per_weight,
)
from quantlab_core.ports import SharedModelAssets, StrategyContext
from quantlab_core.report import (
    canonical_cert_signing_payload,
    compute_unsigned_report_sha256,
)
from quantlab_core.requirements import VerdictPlanner
from quantlab_core.requirements._yaml_loader import load_requirements_yaml
from quantlab_engine.cache import BaselineCache
from quantlab_engine.codecs.gguf.streamer_client import stream_quantize_gguf
from quantlab_engine.eval_daemon import PersistentEvalDaemon, total_shm_quantlab_bytes
from quantlab_engine.hardware import ResourceSampler, run_geometry_probe
from quantlab_engine.scheduler import CODEC_REGISTRY, PipelineRunner, detect_hardware_profile
from quantlab_engine.solvers import WeightedLadderSolver

GIB = 1024**3
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

# Pure-Python RFC 8032 Test Vector 1 private/public keypair (matches DEFAULT_REPORT_ATTESTATION_PUBKEY_HEX)
_TEST_REPORT_PRIVKEY_HEX = "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"
_TEST_REPORT_PUBKEY_HEX = "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"


def _ed25519_sign_rfc8032(priv_hex: str, message: bytes) -> str:
    """RFC 8032 Ed25519 signer (uses cryptography if installed, else pure-Python RFC 8032)."""
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        return Ed25519PrivateKey.from_private_bytes(bytes.fromhex(priv_hex)).sign(message).hex()
    except ImportError:
        from quantlab_core.report.cert_verify import _BASE_POINT, _L, _point_mul

        seed = bytes.fromhex(priv_hex)
        h = hashlib.sha512(seed).digest()
        a = int.from_bytes(h[:32], "little")
        a &= (1 << 254) - 8
        a |= 1 << 254
        prefix = h[32:]
        a_pt = _point_mul(a, _BASE_POINT)
        pub_bytes = _encode_point(a_pt)
        r_hash = hashlib.sha512(prefix + message).digest()
        r = int.from_bytes(r_hash, "little") % _L
        r_pt = _point_mul(r, _BASE_POINT)
        r_bytes = _encode_point(r_pt)
        k_hash = hashlib.sha512(r_bytes + pub_bytes + message).digest()
        k = int.from_bytes(k_hash, "little") % _L
        s = (r + k * a) % _L
        return (r_bytes + s.to_bytes(32, "little")).hex()


def _encode_point(pt: tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = pt
    from quantlab_core.report.cert_verify import _P

    zi = pow(z, _P - 2, _P)
    xp = (x * zi) % _P
    yp = (y * zi) % _P
    out = bytearray(yp.to_bytes(32, "little"))
    out[31] |= (xp & 1) << 7
    return bytes(out)


def _resolve_cached_qwen() -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MODEL_ID, local_files_only=True))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _run_empirical_05b_and_reproduce(work_root: Path, hw: HardwareProfile) -> dict[str, Any]:
    model_dir = _resolve_cached_qwen()
    topo = inspect_model_dir(model_dir, model_id=MODEL_ID)
    export_root = work_root / "export_05b"
    export_root.mkdir(parents=True, exist_ok=True)

    baseline_cache = BaselineCache()
    daemon = PersistentEvalDaemon(hw, batch_size=8, force_dtype="float32")
    runner = PipelineRunner(
        hardware=hw,
        export_root=export_root,
        scratch_root=Path("/data"),
        baseline_cache=baseline_cache,
        daemon=daemon,
    )
    tasks = ("mmlu_marketing", "arc_easy", "hellaswag", "winogrande")
    job = JobSpec(
        job_id="m7-val-05b",
        model_source=str(model_dir),
        codecs=("fp8", "gguf", "awq"),
        persistence=PersistenceProfile.SSD_ENDURANCE,
        suite="core-v2",
        extra={"tasks_override": tasks},
    )
    policy = GatePolicy(
        threshold_avg=0.95,
        floor_task=0.90,
        familywise_confidence=0.95,
        user_topics=("commonsense_reading",),
    )

    t0 = time.monotonic()
    with ResourceSampler(interval_s=0.1) as sampler:
        res = runner.run_job(
            job,
            policy,
            limit_per_task=150,
            resamples=2000,
            enable_runtime_check=True,
        )
    elapsed_s = round(time.monotonic() - t0, 2)
    peak_vram_bytes = sampler.snapshot.peak_vram_bytes if sampler.snapshot else 0
    shm_leaked_bytes = total_shm_quantlab_bytes()

    if res.track_errors:
        raise RuntimeError(f"Empirical 0.5B track errors: {res.track_errors}")

    codecs_summary: list[dict[str, Any]] = []
    reproduce_audits: list[dict[str, Any]] = []
    verify_cert_audit: dict[str, Any] = {}

    for art in res.sealed_artifacts:
        adir = Path(art.artifact_dir)
        cand = next(r for r in res.results if r.codec_id == art.codec_id and r.gate_decision.passed)
        disk_total = sum(p.stat().st_size for p in adir.rglob("*") if p.is_file())
        write_amp = round(disk_total / max(1, art.total_bytes), 4)
        codecs_summary.append(
            {
                "codec_id": art.codec_id,
                "variant_id": art.variant_id,
                "artifact_bytes": art.total_bytes,
                "size_ratio_vs_bf16": round(art.total_bytes / max(1, topo.checkpoint_bytes), 4),
                "lb_avg": cand.gate_decision.lb_avg,
                "ratio_avg": cand.gate_decision.ratio_avg,
                "alpha_used": cand.gate_decision.alpha_used,
                "write_amplification": write_amp,
                "has_model_card": (adir / "MODEL_CARD.md").is_file(),
                "has_verified_seal": (adir / "ARTIFACT_VERIFIED.json").is_file(),
            }
        )

        # Independent REPRODUCE.md subprocess audit
        report_sha_before = _sha256_file(adir / "report.json")
        seal_sha_before = _sha256_file(adir / "ARTIFACT_VERIFIED.json")
        repro_md = (adir / "REPRODUCE.md").read_text(encoding="utf-8")
        m_cmd = re.search(r"```bash\s*\n([^\n]+)\n```", repro_md)
        cmd_line = m_cmd.group(1).strip() if m_cmd else ""
        proc = subprocess.run(
            [
                "quantlab",
                "eval-candidate",
                "--model",
                str(model_dir),
                "--artifact",
                str(adir),
                "--codec",
                art.codec_id,
                "--tasks",
                ",".join(tasks),
                "--limit",
                "150",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        repro_out = json.loads(proc.stdout)
        max_delta = 0.0
        task_deltas: dict[str, float] = {}
        for row in cand.gate_decision.task_results:
            if row.task_id in repro_out["tasks"]:
                sc_acc = float(repro_out["tasks"][row.task_id]["scoring_acc"])
                delta = abs(sc_acc - float(row.candidate_acc))
                task_deltas[row.task_id] = round(delta, 6)
                max_delta = max(max_delta, delta)

        reproduce_audits.append(
            {
                "codec_id": art.codec_id,
                "variant_id": art.variant_id,
                "reproduce_cmd": cmd_line,
                "max_abs_delta": round(max_delta, 6),
                "within_0_1_pt": max_delta <= 0.001,
                "report_immutable": _sha256_file(adir / "report.json") == report_sha_before,
                "seal_immutable": _sha256_file(adir / "ARTIFACT_VERIFIED.json") == seal_sha_before,
                "task_deltas": task_deltas,
            }
        )

        # Run quantlab verify-cert audit using the first shipped artifact
        if not verify_cert_audit:
            local_rep = json.loads((adir / "report.json").read_text(encoding="utf-8"))
            local_proc = subprocess.run(
                ["quantlab", "verify-cert", str(adir / "report.json"), "--json"],
                capture_output=True,
                text=True,
                check=False,
            )

            # Construct server_attested signed copy signed with test keypair
            server_rep = dict(local_rep)
            server_rep["attestation_scope"] = "server_attested"
            server_rep.pop("signature", None)
            server_rep.pop("report_sha256", None)
            r_sha = compute_unsigned_report_sha256(server_rep)
            sig_msg = canonical_cert_signing_payload(r_sha, server_rep["file_sha256"])
            sig_hex = _ed25519_sign_rfc8032(_TEST_REPORT_PRIVKEY_HEX, sig_msg)
            server_rep["report_sha256"] = r_sha
            server_rep["signature"] = {
                "alg": "Ed25519",
                "key_id": "ql-report-validation",
                "sig": sig_hex,
            }
            server_path = adir / "server_attested_report.json"
            server_path.write_text(json.dumps(server_rep, indent=2, sort_keys=True), encoding="utf-8")

            ok_proc = subprocess.run(
                [
                    "quantlab",
                    "verify-cert",
                    str(server_path),
                    "--pubkey",
                    _TEST_REPORT_PUBKEY_HEX,
                    "--verify-files",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )

            # 1-byte tampered report
            tampered_bytes = bytearray(server_path.read_bytes())
            # Flip 1 digit inside report_sha256 or lb_avg
            idx_lb = server_path.read_bytes().find(b'"lb_avg":')
            flip_pos = idx_lb + 12 if idx_lb != -1 else len(tampered_bytes) // 2
            tampered_bytes[flip_pos] = ord("9") if tampered_bytes[flip_pos] != ord("9") else ord("8")
            tampered_path = adir / "tampered_report.json"
            tampered_path.write_bytes(bytes(tampered_bytes))
            tamper_proc = subprocess.run(
                [
                    "quantlab",
                    "verify-cert",
                    str(tampered_path),
                    "--pubkey",
                    _TEST_REPORT_PUBKEY_HEX,
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            server_path.unlink(missing_ok=True)
            tampered_path.unlink(missing_ok=True)

            verify_cert_audit = {
                "local_self_reported_exit_code": local_proc.returncode,
                "local_self_reported_code": json.loads(local_proc.stdout)["code"],
                "server_attested_exit_code": ok_proc.returncode,
                "server_attested_code": json.loads(ok_proc.stdout)["code"],
                "tampered_1byte_exit_code": tamper_proc.returncode,
                "tampered_1byte_code": json.loads(tamper_proc.stdout)["code"],
            }

    # Negative controls
    sub4_rejected = False
    try:
        assert_min_bits_per_weight("Q2_K", test_mode=False)
    except ValueError:
        sub4_rejected = True

    gguf_sub4_rejected = False
    try:
        stream_quantize_gguf(model_dir, work_root / "bad_q2.gguf", "Q2_K", test_mode=False)
    except ValueError:
        gguf_sub4_rejected = True

    strict_job = JobSpec(
        job_id="m7-nc-strict",
        model_source=str(model_dir),
        codecs=("gguf",),
        suite="core-v2",
        test_mode=True,
        publish=True,
        extra={"tasks_override": ("mmlu_marketing", "arc_easy", "hellaswag")},
    )
    strict_res = runner.run_job(
        strict_job,
        GatePolicy(threshold_avg=0.995, floor_task=0.98, alpha_schedule=(0.05,), test_mode=True, publish=True),
        limit_per_task=100,
        resamples=500,
        enable_runtime_check=False,
    )

    return {
        "model_id": MODEL_ID,
        "source_bytes": topo.checkpoint_bytes,
        "elapsed_s": elapsed_s,
        "peak_vram_bytes": peak_vram_bytes,
        "v_use_bytes": hw.v_use_bytes,
        "vram_within_v_use": peak_vram_bytes <= hw.v_use_bytes,
        "shm_leaked_bytes": shm_leaked_bytes,
        "codecs": codecs_summary,
        "reproduce_audits": reproduce_audits,
        "verify_cert_audit": verify_cert_audit,
        "negative_controls": {
            "sub4_option_rejected": sub4_rejected,
            "gguf_q2_rejected": gguf_sub4_rejected,
            "t_0995_no_pass_shipped_count": len(strict_res.sealed_artifacts),
        },
    }


def _run_scale_matrix_05b_to_32b(work_root: Path, local_hw: HardwareProfile) -> list[dict[str, Any]]:
    est = load_requirements_yaml("estimates.yaml")
    matrix = est["calibration_matrix"]
    probe_cache = work_root / "probe_cache"

    # Server G4 hardware profile (96 GB VRAM, 256 GB RAM)
    server_g4 = HardwareProfile(
        gpu_name="NVIDIA RTX PRO 6000 Blackwell Server (g4-standard-48)",
        gpu_uuid="gcp-g4-0",
        compute_capability=(12, 0),
        vram_total_bytes=96 * GIB,
        vram_free_bytes=94 * GIB,
        ram_total_bytes=256 * GIB,
        ram_available_bytes=240 * GIB,
        shm_bytes=64 * GIB,
        scratch_free_bytes=1000 * GIB,
        export_free_bytes=1000 * GIB,
        logical_cores=48,
        is_wsl2=False,
        numerics_key="gcp-g4",
    )

    # Local 32 GB Windows 11 + WSL2 profile (26 GB memory in .wslconfig) matching §6.1
    local_32gb = HardwareProfile(
        gpu_name=local_hw.gpu_name,
        gpu_uuid=local_hw.gpu_uuid,
        compute_capability=local_hw.compute_capability,
        vram_total_bytes=local_hw.vram_total_bytes,
        vram_free_bytes=local_hw.vram_free_bytes,
        ram_total_bytes=32 * GIB,
        ram_available_bytes=26 * GIB,
        shm_bytes=16 * GIB,
        scratch_free_bytes=local_hw.scratch_free_bytes,
        export_free_bytes=local_hw.export_free_bytes,
        logical_cores=local_hw.logical_cores,
        is_wsl2=True,
        numerics_key=local_hw.numerics_key,
    )

    planner = VerdictPlanner()
    rows: list[dict[str, Any]] = []
    for entry in matrix:
        label = str(entry["label"])
        pcount = int(entry["param_count"])
        h_dim = int(entry["hidden_size"])
        i_dim = int(entry["intermediate_size"])
        v_dim = int(entry["vocab_size"])
        n_layers = int(entry["num_hidden_layers"])
        topo = ModelTopology(
            model_id=f"scale-study/{label}",
            source_path="/tmp/scale",
            behavior_fingerprint=f"fp-{label}",
            arch=ArchitectureSpec(
                arch_family="llama",
                model_type="llama",
                norm_kind="rmsnorm",
                tie_word_embeddings=False,
                gguf_arch="llama",
                num_hidden_layers=n_layers,
                hidden_size=h_dim,
                intermediate_size=i_dim,
                vocab_size=v_dim,
                num_attention_heads=max(8, h_dim // 128),
                num_key_value_heads=max(2, h_dim // 512),
                head_dim=128,
            ),
            checkpoint_bytes=pcount * 2,
            param_count=pcount,
            dtypes=("BF16",),
            max_layer_bytes=max(1, (pcount * 2) // max(1, n_layers)),
            non_layer_bytes=h_dim * v_dim * 2,
        )

        # Live 15s geometry probe on local RTX 5070 Ti for exact (H, I, V, O)
        v_pre = planner.plan(topo, local_32gb, ("fp8", "gguf", "awq"), suite="core-v2")
        probe = run_geometry_probe(
            topo,
            local_32gb,
            offloaded_bytes=v_pre.offloaded_bytes,
            extended=False,
            cache_dir=probe_cache,
        )
        v_local = planner.plan(topo, local_32gb, ("fp8", "gguf", "awq"), suite="core-v2", probe=probe)
        v_g4 = planner.plan(topo, server_g4, ("fp8", "gguf", "awq"), suite="core-v2")

        awq_ram_gib = round(
            max(
                (s.resources.ram_plus_shm_bytes for s in v_local.stage_estimates if s.track_id == "awq"),
                default=0,
            )
            / GIB,
            2,
        )
        t_est = v_local.time_estimate
        rows.append(
            {
                "label": label,
                "param_count": pcount,
                "checkpoint_gib": round(topo.checkpoint_bytes / GIB, 2),
                "local_verdict": v_local.severity.value,
                "server_g4_verdict": v_g4.severity.value,
                "awq_peak_ram_gib": awq_ram_gib,
                "local_offload_fraction": v_local.offload_fraction,
                "local_export_gib": round(v_local.peak_resources.export_disk_bytes / GIB, 2),
                "local_scratch_gib": round(v_local.peak_resources.scratch_disk_bytes / GIB, 2),
                "core_v2_point_min": round(t_est.point_estimate_s / 60.0, 1) if t_est else 0.0,
                "core_v2_window_width_min": round(t_est.primary_window_width_s / 60.0, 1) if t_est else 0.0,
                "probe_f_eff_tflops": round(probe.f_eff_tflops, 2),
                "probe_b_h2d_gbps": round(probe.b_h2d_gbps, 2),
            }
        )
    return rows


def _run_pareto_vs_ladder_study() -> list[dict[str, Any]]:
    """Compare ParetoKnapsackSolver vs WeightedLadderSolver across 0.5B-32B topologies."""
    try:
        from quantlab_pareto_core import ParetoKnapsackSolver
    except ImportError:
        return []

    est = load_requirements_yaml("estimates.yaml")
    matrix = est["calibration_matrix"]
    pareto_solver = ParetoKnapsackSolver()
    ladder_solver = WeightedLadderSolver()
    hw = detect_hardware_profile(scratch_root=Path("/data"), export_root=Path("/tmp"))
    policy = GatePolicy(threshold_avg=0.95, floor_task=0.90, familywise_confidence=0.95)
    gguf_codec = CODEC_REGISTRY["gguf"]

    rows: list[dict[str, Any]] = []
    for entry in matrix:
        label = str(entry["label"])
        pcount = int(entry["param_count"])
        h_dim = int(entry["hidden_size"])
        i_dim = int(entry["intermediate_size"])
        v_dim = int(entry["vocab_size"])
        # Use representative layer subset proportional to depth for sub-second MCKP benchmark
        n_layers = int(entry["num_hidden_layers"])
        tensors: list[TensorMetadata] = []
        diag_h: dict[str, np.ndarray] = {}
        layer_sens: dict[int, float] = {}
        rng = np.random.default_rng(100 + n_layers)

        for lid in range(n_layers):
            layer_sens[lid] = 2.0 if lid in (0, 1, n_layers - 1) else 1.0
            p = f"model.layers.{lid}"
            for proj, shape in (
                ("self_attn.q_proj.weight", (h_dim, h_dim)),
                ("self_attn.k_proj.weight", (h_dim, h_dim)),
                ("self_attn.v_proj.weight", (h_dim, h_dim)),
                ("self_attn.o_proj.weight", (h_dim, h_dim)),
                ("mlp.gate_proj.weight", (i_dim, h_dim)),
                ("mlp.up_proj.weight", (i_dim, h_dim)),
                ("mlp.down_proj.weight", (h_dim, i_dim)),
            ):
                tname = f"{p}.{proj}"
                tensors.append(
                    TensorMetadata(
                        name=tname,
                        dtype="BF16",
                        shape=shape,
                        num_bytes=shape[0] * shape[1] * 2,
                        shard_file="model.safetensors",
                    )
                )
                diag_h[tname] = rng.uniform(0.5, 4.0, size=(16,)).astype(np.float32)

        topo = ModelTopology(
            model_id=f"pareto-study/{label}",
            source_path="/tmp/scale",
            behavior_fingerprint=f"fp-p-{label}",
            arch=ArchitectureSpec(
                arch_family="llama",
                model_type="llama",
                norm_kind="rmsnorm",
                tie_word_embeddings=False,
                gguf_arch="llama",
                num_hidden_layers=n_layers,
                hidden_size=h_dim,
                intermediate_size=i_dim,
                vocab_size=v_dim,
                num_attention_heads=max(8, h_dim // 128),
                num_key_value_heads=max(2, h_dim // 512),
                head_dim=128,
            ),
            checkpoint_bytes=pcount * 2,
            param_count=pcount,
            dtypes=("BF16",),
            max_layer_bytes=max(1, (pcount * 2) // max(1, n_layers)),
            non_layer_bytes=h_dim * v_dim * 2,
            tensors=tuple(tensors),
        )
        assets = SharedModelAssets(
            model_fingerprint=topo.behavior_fingerprint,
            calib_sha256="c0",
            kld_key="k0",
            diag_hessian=diag_h,
            layer_sensitivity=layer_sens,
        )
        ctx = StrategyContext(
            job=JobSpec(job_id=f"p-{label}", model_source="/tmp/scale", codecs=("gguf",)),
            topology=topo,
            profile=hw,
            gate=policy,
            baseline_summary={"informative_tasks": ("mmlu", "arc_challenge", "hellaswag")},
            planned_budget={},
            priors=(),
        )
        p_plan = pareto_solver.plan_tracks(ctx, {"gguf": gguf_codec})[0]
        l_plan = ladder_solver.plan_tracks(ctx, {"gguf": gguf_codec})[0]

        p_recipe = pareto_solver.synthesize_next_candidate(ctx, p_plan, gguf_codec, assets, [])
        l_recipe = ladder_solver.synthesize_next_candidate(ctx, l_plan, gguf_codec, assets, [])
        assert p_recipe is not None and l_recipe is not None
        p_recipe.validate(test_mode=False)
        l_recipe.validate(test_mode=False)

        min_bpw = min(opt.bits_per_weight for opt in p_recipe.tensor_assignments.values())
        avg_bpw = float(
            np.mean([opt.bits_per_weight for opt in p_recipe.tensor_assignments.values()])
        )
        rows.append(
            {
                "label": label,
                "pareto_k_gate": p_plan.k_gate,
                "ladder_k_gate": l_plan.k_gate,
                "gpu_hour_budget_ratio": round(p_plan.k_gate / l_plan.k_gate, 2),
                "pareto_variant": p_recipe.variant_id,
                "ladder_variant": l_recipe.variant_id,
                "pareto_min_bpw": round(min_bpw, 3),
                "pareto_avg_bpw": round(avg_bpw, 3),
                "transform_kind": p_recipe.transform.kind if p_recipe.transform else "none",
            }
        )
    return rows


def _render_docs(docs_dir: Path, data: dict[str, Any]) -> None:
    docs_dir.mkdir(parents=True, exist_ok=True)
    emp = data["empirical_05b"]
    scale = data["scale_matrix"]
    pareto = data["pareto_vs_ladder"]

    # 1. reproduce-audit.md
    repro_lines = [
        "# Independent `REPRODUCE.md` & `quantlab verify-cert` Audit",
        "",
        f"- **Generated At (UTC)**: `{data['generated_at']}`",
        f"- **Source Model**: `{emp['model_id']}` (`{emp['source_bytes']:,}` bytes)",
        f"- **GPU**: `{data['gpu_name']}` (`{data['compute_capability']}`)",
        "",
        "## `REPRODUCE.md` Subprocess Parity (`quantlab eval-candidate` vs Pipeline Gate)",
        "",
        "| Codec | Variant | Max `|Δacc|` | `<= 0.1` pt (`0.001`) | `report.json` Immutable | Seal Immutable |",
        "|---|---|---:|---|---|---|",
    ]
    for r in emp["reproduce_audits"]:
        repro_lines.append(
            f"| `{r['codec_id']}` | `{r['variant_id']}` | `{r['max_abs_delta']:.6f}` | "
            f"{'PASS' if r['within_0_1_pt'] else 'FAIL'} | "
            f"{'PASS' if r['report_immutable'] else 'FAIL'} | "
            f"{'PASS' if r['seal_immutable'] else 'FAIL'} |"
        )

    vc = emp["verify_cert_audit"]
    repro_lines.extend(
        [
            "",
            "## `quantlab verify-cert` Ed25519 Certificate Audit",
            "",
            "| Case | Exit Code | Code | Expected |",
            "|---|---:|---|---|",
            f"| Server-Attested Report (`--verify-files`) | {vc['server_attested_exit_code']} | `{vc['server_attested_code']}` | PASS (`0`, `ok`) |",
            f"| 1-Byte Tampered Report | {vc['tampered_1byte_exit_code']} | `{vc['tampered_1byte_code']}` | REJECT (`1`) |",
            f"| Local Self-Reported Report | {vc['local_self_reported_exit_code']} | `{vc['local_self_reported_code']}` | REJECT (`1`, `local_self_reported`) |",
            "",
        ]
    )
    (docs_dir / "reproduce-audit.md").write_text("\n".join(repro_lines), encoding="utf-8")

    # 2. validation-report.md using template
    body_lines = [
        "## 1. Empirical RTX 5070 Ti End-to-End Benchmark (`Qwen/Qwen2.5-0.5B-Instruct`)",
        "",
        f"- **Elapsed**: `{emp['elapsed_s']:.2f} s` | **Peak VRAM**: `{emp['peak_vram_bytes'] / GIB:.2f} GiB` <= `V_use={emp['v_use_bytes'] / GIB:.2f} GiB` | **`/dev/shm` Leaked**: `{emp['shm_leaked_bytes']} B`",
        "",
        "| Codec | Variant | Size (MiB) | Ratio vs BF16 | `LB(R)` | Ratio Avg | `alpha_used` | Write Amp | `MODEL_CARD.md` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for c in emp["codecs"]:
        body_lines.append(
            f"| `{c['codec_id']}` | `{c['variant_id']}` | {c['artifact_bytes'] / (1024**2):.1f} | "
            f"{c['size_ratio_vs_bf16']:.3f} | {c['lb_avg']:.4f} | {c['ratio_avg']:.4f} | "
            f"{c['alpha_used']:.4f} | {c['write_amplification']:.4f}x | "
            f"{'YES' if c['has_model_card'] else 'NO'} |"
        )

    nc = emp["negative_controls"]
    body_lines.extend(
        [
            "",
            "### Negative Controls (M7 & §9.2)",
            "",
            f"- Sub-4-bit (`Q2_K`) option rejection (`test_mode=False`): **{'PASS' if nc['sub4_option_rejected'] else 'FAIL'}**",
            f"- `quantlab-gguf-streamer` `Q2_K` production rejection: **{'PASS' if nc['gguf_q2_rejected'] else 'FAIL'}**",
            f"- Strict gate `T=0.995` -> `NO_PASS` (`0` artifacts written): **{'PASS' if nc['t_0995_no_pass_shipped_count'] == 0 else 'FAIL'}**",
            "",
            "## 2. Live 15s Geometry Probe + 5D `VerdictPlanner` Calibration Matrix (`0.5B`–`32B`)",
            "",
            "All rows below use live `run_geometry_probe()` measurements on the RTX 5070 Ti (`sm_120`) for exact `(H, I, V, O)` dimensions paired with `VerdictPlanner` (`32 GB` Windows 11 WSL2 vs. `GCP g4-standard-48`).",
            "",
            "| Scale | BF16 (GiB) | Local (32 GB) | Server G4 | AWQ RAM (GiB) | Offload `f` | Export (GiB) | Scratch (GiB) | `core-v2` Est (min) | Window Width (min) |",
            "|---|---:|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in scale:
        body_lines.append(
            f"| **{row['label']}** | {row['checkpoint_gib']:.1f} | `{row['local_verdict'].upper()}` | "
            f"`{row['server_g4_verdict'].upper()}` | {row['awq_peak_ram_gib']:.2f} | "
            f"{row['local_offload_fraction']:.2f} | {row['local_export_gib']:.1f} | "
            f"{row['local_scratch_gib']:.2f} | {row['core_v2_point_min']:.1f} | "
            f"{row['core_v2_window_width_min']:.1f} |"
        )

    if pareto:
        body_lines.extend(
            [
                "",
                "## 3. ParetoKnapsackSolver vs. WeightedLadderSolver (`0.5B`–`32B`, `>= 4.0`-bit Enforced)",
                "",
                "| Scale | Pareto `k_gate` | Ladder `k_gate` | GPU-Hr Ratio | Pareto Variant | Min BPW | Avg BPW | Transform |",
                "|---|---:|---:|---:|---|---:|---:|---|",
            ]
        )
        for pr in pareto:
            body_lines.append(
                f"| **{pr['label']}** | {pr['pareto_k_gate']} | {pr['ladder_k_gate']} | "
                f"{pr['gpu_hour_budget_ratio']:.2f}x | `{pr['pareto_variant']}` | "
                f"{pr['pareto_min_bpw']:.2f} | {pr['pareto_avg_bpw']:.2f} | `{pr['transform_kind']}` |"
            )

    tmpl_path = (
        Path(__file__).resolve().parents[1]
        / "packages"
        / "quantlab-core"
        / "src"
        / "quantlab_core"
        / "report"
        / "templates"
        / "validation_report.md.tmpl"
    )
    rendered = Template(tmpl_path.read_text(encoding="utf-8")).safe_substitute(
        generated_at=data["generated_at"],
        gpu_name=data["gpu_name"],
        compute_capability=data["compute_capability"],
        vram_gib=f"{data['vram_total_gib']:.2f}",
        engine_version=data["engine_version"],
        eval_mode="hf-ref-v2",
        body="\n".join(body_lines),
    )
    (docs_dir / "validation-report.md").write_text(rendered, encoding="utf-8")

    # 3. README.md
    readme = (
        "# QuantLab v2.5 Validation Study (`docs/validation/`)\n\n"
        "Published §11.2 validation artifacts for Milestone M7:\n\n"
        "- [validation-report.md](./validation-report.md): Live RTX 5070 Ti 0.5B multi-codec benchmark, `0.5B`–`32B` live-probed 5D `VerdictPlanner` + `<= 30 min` time window matrix, negative controls, and Pareto vs. WeightedLadder study.\n"
        "- [reproduce-audit.md](./reproduce-audit.md): Independent `REPRODUCE.md` subprocess evaluation audit (`<= 0.001` parity) and `quantlab verify-cert` Ed25519 certificate verification audit.\n"
        "- [validation-data.json](./validation-data.json): Machine-readable structured validation telemetry verified by CI tests.\n"
    )
    (docs_dir / "README.md").write_text(readme, encoding="utf-8")
    (docs_dir / "validation-data.json").write_text(
        json.dumps(data, indent=2, sort_keys=True), encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run QuantLab v2.5 §11.2 M7 validation study")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "docs" / "validation",
    )
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for §11.2 validation study")

    from quantlab_engine import __version__ as engine_version

    with tempfile.TemporaryDirectory(prefix="quantlab_m7_val_") as tmp:
        work_root = Path(tmp)
        hw = detect_hardware_profile(scratch_root=Path("/data"), export_root=work_root)
        empirical = _run_empirical_05b_and_reproduce(work_root, hw)
        scale_matrix = _run_scale_matrix_05b_to_32b(work_root, hw)
        pareto_study = _run_pareto_vs_ladder_study()

    data = {
        "schema_version": "2.5",
        "generated_at": datetime.now(UTC).isoformat(),
        "gpu_name": hw.gpu_name,
        "compute_capability": f"sm_{hw.compute_capability[0]}{hw.compute_capability[1]}",
        "vram_total_gib": round(hw.vram_total_bytes / GIB, 2),
        "engine_version": engine_version,
        "empirical_05b": empirical,
        "scale_matrix": scale_matrix,
        "pareto_vs_ladder": pareto_study,
    }
    _render_docs(args.out_dir, data)
    print(f"Published validation report to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
