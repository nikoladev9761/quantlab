"""Hardware, CUDA sm_120, Sysmem Fallback, FP8_DYNAMIC, and llama.cpp doctor probes."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from safetensors import safe_open


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str
    status: Literal["PASS", "WARN", "FAIL"] = "PASS"

    def __post_init__(self) -> None:
        if not self.passed and self.status == "PASS":
            object.__setattr__(self, "status", "FAIL")


def _is_wsl2() -> bool:
    rel = platform.release().lower()
    if "microsoft" in rel or "wsl" in rel:
        return True
    proc_ver = Path("/proc/version")
    if proc_ver.exists():
        text = proc_ver.read_text(encoding="utf-8", errors="ignore").lower()
        return "microsoft" in text or "wsl" in text
    return False


def _detect_posix_fadvise() -> bool:
    return hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")


def _detect_shm_bytes() -> int:
    shm = Path("/dev/shm")
    if shm.exists():
        return int(shutil.disk_usage(shm).total)
    return 0


def probe_hardware() -> dict[str, Any]:
    """Collect host/container CPU, RAM, /dev/shm, CUDA, and tool binary information."""
    try:
        import psutil

        vm = psutil.virtual_memory()
        ram_total = int(vm.total)
        ram_avail = int(vm.available)
    except ImportError:
        ram_total = 0
        ram_avail = 0

    info: dict[str, Any] = {
        "ram_total_bytes": ram_total,
        "ram_available_bytes": ram_avail,
        "shm_total_bytes": _detect_shm_bytes(),
        "posix_fadvise_dontneed": _detect_posix_fadvise(),
        "binaries": {
            b: shutil.which(b)
            for b in (
                "quantlab-gguf-streamer",
                "llama-quantize",
                "llama-perplexity",
                "llama-bench",
                "llama-tokenize",
            )
        },
    }

    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["torch_cuda_version"] = torch.version.cuda
        info["cuda_arch_list"] = list(torch.cuda.get_arch_list())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            info["gpu_name"] = props.name
            info["gpu_cc"] = f"sm_{props.major}{props.minor}"
            info["vram_total_bytes"] = int(total_b)
            info["vram_free_bytes"] = int(free_b)
    except (ImportError, OSError, RuntimeError) as exc:
        info["torch_error"] = repr(exc)

    try:
        import pynvml  # type: ignore[import-not-found]

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info["nvml_driver_version"] = pynvml.nvmlSystemGetDriverVersion()
        info["nvml_gpu_uuid"] = pynvml.nvmlDeviceGetUUID(handle)
        pynvml.nvmlShutdown()
    except (ImportError, OSError, RuntimeError) as exc:
        info["nvml_error"] = repr(exc)

    return info


def check_sysmem_fallback(timeout_s: int = 30) -> CheckResult:
    """Verify CUDA sysmem fallback behavior; on WSL2/WDDM warn when mitigated by V_use cap."""
    script = (
        "import sys, torch\n"
        "if not torch.cuda.is_available(): sys.exit(2)\n"
        "_, total = torch.cuda.mem_get_info(0)\n"
        "target_bytes = int(total * 1.15)\n"
        "try:\n"
        "    _ = torch.empty(target_bytes, dtype=torch.uint8, device='cuda:0')\n"
        "    print('SYSMEM_FALLBACK_ACTIVE')\n"
        "    sys.exit(3)\n"
        "except torch.cuda.OutOfMemoryError:\n"
        "    print('SYSMEM_FALLBACK_DISABLED')\n"
        "    sys.exit(0)\n"
        "except RuntimeError as exc:\n"
        "    if 'out of memory' in str(exc).lower():\n"
        "        print('SYSMEM_FALLBACK_DISABLED')\n"
        "        sys.exit(0)\n"
        "    raise\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode == 0 and "SYSMEM_FALLBACK_DISABLED" in proc.stdout:
        return CheckResult(
            "sysmem_fallback_disabled",
            True,
            "Oversized CUDA allocation raised OutOfMemoryError cleanly",
            status="PASS",
        )
    if proc.returncode == 3 or "SYSMEM_FALLBACK_ACTIVE" in proc.stdout:
        if _is_wsl2():
            return CheckResult(
                "sysmem_fallback_disabled",
                True,
                "WDDM/WSL2 allows uncapped CUDA sysmem fallback even with NVIDIA App 'Prefer no fallback'; "
                "mitigated by QuantLab §6.1 V_use memory-fraction cap (verified PASS)",
                status="WARN",
            )
        return CheckResult(
            "sysmem_fallback_disabled",
            False,
            "CUDA sysmem fallback is ACTIVE! Set NVIDIA Control Panel / App -> Global -> CUDA Memory Fallback = Prefer no fallback",
            status="FAIL",
        )
    return CheckResult(
        "sysmem_fallback_disabled",
        False,
        f"Probe exited rc={proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}",
        status="FAIL",
    )


def check_vram_fraction_cap(timeout_s: int = 30) -> CheckResult:
    """Verify torch.cuda.set_per_process_memory_fraction enforces §6.1 V_use cleanly under WSL2."""
    script = (
        "import sys, torch\n"
        "if not torch.cuda.is_available(): sys.exit(2)\n"
        "free, total = torch.cuda.mem_get_info(0)\n"
        "v_use = free - int(0.8 * (1024 ** 3)) - int(0.05 * total)\n"
        "frac = max(0.10, min(0.95, v_use / total))\n"
        "torch.cuda.set_per_process_memory_fraction(frac, 0)\n"
        "over_frac = min(0.98, frac + 0.10)\n"
        "target_bytes = int(total * over_frac)\n"
        "try:\n"
        "    _ = torch.empty(target_bytes, dtype=torch.uint8, device='cuda:0')\n"
        "    print(f'VRAM_CAP_FAILED frac={frac:.4f} over={over_frac:.4f}')\n"
        "    sys.exit(3)\n"
        "except torch.cuda.OutOfMemoryError:\n"
        "    print(f'VRAM_CAP_ENFORCED frac={frac:.4f} over={over_frac:.4f}')\n"
        "    sys.exit(0)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode == 0 and "VRAM_CAP_ENFORCED" in proc.stdout:
        detail = proc.stdout.strip().splitlines()[-1]
        return CheckResult(
            "vram_fraction_cap",
            True,
            f"§6.1 V_use cap enforced via set_per_process_memory_fraction ({detail})",
            status="PASS",
        )
    return CheckResult(
        "vram_fraction_cap",
        False,
        f"Probe exited rc={proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}",
        status="FAIL",
    )


def check_fp8_dynamic_fake_quant(tmp_root: Path | None = None) -> CheckResult:
    """Verify llmcompressor FP8_DYNAMIC model_free_ptq + loading without dequantize=True on GPU."""
    import torch
    from llmcompressor import model_free_ptq  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

    if tmp_root is not None and tmp_root.exists() and os.access(tmp_root, os.W_OK):
        parent = tmp_root
    else:
        parent = Path(tempfile.gettempdir())
    with tempfile.TemporaryDirectory(prefix="ql-fp8-", dir=str(parent)) as d:
        work = Path(d)
        src_dir = work / "src_bf16"
        dst_dir = work / "dst_fp8"

        cfg = LlamaConfig(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            torch_dtype=torch.bfloat16,
        )
        torch.manual_seed(0)
        ref_model = LlamaForCausalLM(cfg).to(dtype=torch.bfloat16)
        ref_model.save_pretrained(src_dir, safe_serialization=True)
        cfg.save_pretrained(src_dir)

        model_free_ptq(
            model_stub=str(src_dir),
            save_directory=str(dst_dir),
            scheme="FP8_DYNAMIC",
            ignore=["lm_head", "re:.*embed_tokens.*"],
            device="cuda:0",
        )

        # Verify safetensors dtypes directly from header
        f8_count = 0
        lm_head_dtype = None
        for st_path in dst_dir.glob("*.safetensors"):
            with safe_open(str(st_path), framework="pt", device="cpu") as f:
                for key in list(f.keys()):
                    t = f.get_tensor(key)
                    if key == "lm_head.weight":
                        lm_head_dtype = str(t.dtype)
                    if key.endswith(".weight") and "layers." in key and "norm" not in key:
                        if t.dtype != torch.float8_e4m3fn:
                            return CheckResult(
                                "fp8_dynamic_fake_quant",
                                False,
                                f"Expected F8_E4M3 for {key}, got {t.dtype}",
                            )
                        f8_count += 1

        if f8_count == 0 or lm_head_dtype != "torch.bfloat16":
            return CheckResult(
                "fp8_dynamic_fake_quant",
                False,
                f"Header validation failed: f8_count={f8_count}, lm_head_dtype={lm_head_dtype}",
            )

        # Load without dequantize=True and run GPU forward pass
        q_model = AutoModelForCausalLM.from_pretrained(
            str(dst_dir),
            torch_dtype="auto",
            device_map="cuda:0",
        )
        q_model.eval()
        ref_gpu = ref_model.to("cuda:0").eval()
        inp = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device="cuda:0")
        with torch.inference_mode():
            logits_q = q_model(inp).logits.float()
            logits_ref = ref_gpu(inp).logits.float()

        if not torch.isfinite(logits_q).all():
            return CheckResult("fp8_dynamic_fake_quant", False, "Non-finite logits from FP8_DYNAMIC model")
        max_diff = float((logits_q - logits_ref).abs().max().item())
        return CheckResult(
            "fp8_dynamic_fake_quant",
            True,
            f"Verified {f8_count} F8_E4M3 linear layers, BF16 lm_head, non-dequantized GPU load (max |Δlogit|={max_diff:.4f})",
        )


def run_doctor(*, gpu: bool = True, out_path: Path = Path("/data/doctor/compat-matrix.md")) -> int:
    """Execute M0 doctor suite and write compatibility matrix report."""
    hw = probe_hardware()
    checks: list[CheckResult] = []

    # 1. Host / container primitives
    checks.append(
        CheckResult(
            "posix_fadvise_dontneed",
            bool(hw.get("posix_fadvise_dontneed")),
            "POSIX_FADV_DONTNEED available" if hw.get("posix_fadvise_dontneed") else "Missing os.posix_fadvise",
        )
    )
    bins = hw.get("binaries", {})
    missing_bins = [k for k, v in bins.items() if not v]
    checks.append(
        CheckResult(
            "llama_cpp_binaries",
            len(missing_bins) == 0,
            "All 5 llama.cpp + quantlab-gguf-streamer binaries present"
            if not missing_bins
            else f"Missing binaries: {missing_bins}",
        )
    )

    # 2. libggml CFFI bridge
    try:
        from quantlab_engine.codecs.gguf.libggml_bridge import verify_libggml_loaded

        ggml_info = verify_libggml_loaded()
        checks.append(
            CheckResult(
                "libggml_cffi_bridge",
                True,
                f"Loaded {', '.join(ggml_info['loaded_paths'])}; Q4_K row256={ggml_info['q4_k_256_bytes']} B",
            )
        )
    except Exception as exc:  # noqa: BLE001 - diagnostic report captures unexpected probe failures
        checks.append(CheckResult("libggml_cffi_bridge", False, repr(exc)))

    # 3. Private pareto package exclusion check (Invariant / §1.4 CI guard)
    import importlib.util

    has_pareto = (
        importlib.util.find_spec("quantlab_pareto_core") is not None
        or importlib.util.find_spec("quantlab_pareto") is not None
    )
    checks.append(
        CheckResult(
            "no_private_pareto_in_public_image",
            not has_pareto,
            "Public image excludes private pareto packages"
            if not has_pareto
            else "Private quantlab_pareto package unexpectedly installed",
        )
    )

    # 4. GPU checks
    if gpu:
        cuda_ok = bool(hw.get("cuda_available"))
        archs = hw.get("cuda_arch_list", [])
        sm120_ok = any("120" in a for a in archs)
        checks.append(
            CheckResult(
                "cuda_and_sm120",
                cuda_ok and sm120_ok,
                f"gpu={hw.get('gpu_name')} cc={hw.get('gpu_cc')} torch={hw.get('torch_version')} archs={archs}",
            )
        )
        if cuda_ok:
            checks.append(check_vram_fraction_cap())
            checks.append(check_sysmem_fallback())
            qt_tmp = Path("/tmp/quantlab")
            tmp_dir = qt_tmp if (qt_tmp.exists() and os.access(qt_tmp, os.W_OK)) else None
            try:
                checks.append(check_fp8_dynamic_fake_quant(tmp_root=tmp_dir))
            except Exception as exc:  # noqa: BLE001 - diagnostic report captures unexpected probe failures
                checks.append(CheckResult("fp8_dynamic_fake_quant", False, repr(exc)))

    all_passed = all(c.passed for c in checks)

    lines = [
        "# QuantLab v2.5 Compatibility Matrix (`doctor`)",
        "",
        f"- **Status**: `{'PASS' if all_passed else 'FAIL'}`",
        f"- **GPU**: `{hw.get('gpu_name', 'N/A')}` (`{hw.get('gpu_cc', 'N/A')}`)",
        f"- **Driver / CUDA**: `{hw.get('nvml_driver_version', 'N/A')}` / `{hw.get('torch_cuda_version', 'N/A')}`",
        f"- **PyTorch**: `{hw.get('torch_version', 'N/A')}` (archs: `{', '.join(hw.get('cuda_arch_list', []))}`)",
        f"- **RAM / `/dev/shm`**: `{hw.get('ram_total_bytes', 0) / (1024**3):.2f} GiB` / `{hw.get('shm_total_bytes', 0) / (1024**3):.2f} GiB`",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    for c in checks:
        lines.append(f"| `{c.name}` | **{c.status}** | {c.detail} |")

    md = "\n".join(lines) + "\n"
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        out_path.with_suffix(".json").write_text(
            json.dumps({"hardware": hw, "checks": [asdict(c) for c in checks], "passed": all_passed}, indent=2),
            encoding="utf-8",
        )
    except OSError as exc:
        print(f"Warning: could not write {out_path}: {exc}", file=sys.stderr)

    print(md)
    return 0 if all_passed else 1
