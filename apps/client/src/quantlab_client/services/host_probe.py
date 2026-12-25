"""Host hardware, NVML GPU, VmmemWSL memory hygiene, and internal SSD probe (§4.1, §6.3)."""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import psutil
from quantlab_core.ir.topology import HardwareProfile
from quantlab_core.requirements import (
    compute_effective_host_ram_bytes,
    compute_host_reserve_bytes,
    compute_recommended_wsl_memory_bytes,
)


@dataclass(frozen=True)
class HostProbeReport:
    """Host probe summary used by the preflight VerdictPanel and SetupWizardDialog."""

    hardware: HardwareProfile
    wsl_vm_working_set_bytes: int
    recommended_wsl_memory_bytes: int
    effective_host_ram_bytes: int
    memory_hygiene_warning: str | None
    storage_supported: bool
    storage_warning: str | None


def is_unc_or_network_path(path: Path) -> bool:
    """Reject obvious UNC / SMB network shares outside §4.1 NVMe/SATA3 SSD scope."""
    raw = str(path)
    if raw.startswith(("\\\\", "//")):
        return True
    if os.name == "nt":
        try:
            drive = path.drive
            if not drive:
                return True
            import ctypes

            drive_root = drive + "\\"
            drive_type = ctypes.windll.kernel32.GetDriveTypeW(drive_root)  # type: ignore[attr-defined]
            # 3 == DRIVE_FIXED (internal NVMe/SATA SSD/HDD), 4 == DRIVE_REMOTE
            if drive_type == 4:
                return True
        except (OSError, AttributeError, ValueError):
            return False
    return False


def detect_wsl_vm_working_set_bytes() -> int:
    """Inspect VmmemWSL held pages so WSL2 held RAM is not double-penalized (§6.3)."""
    if not sys.platform.startswith("win"):
        return 0
    total_ws = 0
    for proc in psutil.process_iter(["name"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if "vmmem" in name:
                mem = proc.memory_info()
                total_ws += int(getattr(mem, "wset", getattr(mem, "rss", 0)))
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return total_ws


def probe_host_hardware(
    *,
    scratch_path: Path | None = None,
    export_path: Path | None = None,
    wsl_memory_limit_bytes: int | None = None,
) -> HostProbeReport:
    """Probe local GPU (NVML), RAM, VmmemWSL working set, and local SSD free space."""
    vm = psutil.virtual_memory()
    ram_total = int(vm.total)
    ram_avail = int(vm.available)
    logical_cores = int(psutil.cpu_count(logical=True) or 2)
    is_wsl2_host = sys.platform.startswith("win")

    wsl_ws = detect_wsl_vm_working_set_bytes() if is_wsl2_host else 0
    if is_wsl2_host:
        rec_wsl_mem = compute_recommended_wsl_memory_bytes(ram_total)
        eff_ram = compute_effective_host_ram_bytes(
            ram_avail,
            wsl_vm_working_set_bytes=wsl_ws,
            wsl_memory_limit_bytes=wsl_memory_limit_bytes or rec_wsl_mem,
        )
    else:
        host_reserve = compute_host_reserve_bytes(ram_total, is_wsl2=False)
        rec_wsl_mem = max(min(ram_total, 4 * (1024**3)), ram_total - host_reserve)
        eff_ram = min(ram_avail, rec_wsl_mem)

    mem_warning: str | None = None
    if eff_ram < int(0.85 * rec_wsl_mem):
        if is_wsl2_host:
            mem_warning = (
                f"Background Windows apps leave only {eff_ram / (1024**3):.1f} GiB available "
                f"(target WSL_memory={rec_wsl_mem / (1024**3):.1f} GiB). Close heavy apps before running."
            )
        else:
            mem_warning = (
                f"Background apps leave only {eff_ram / (1024**3):.1f} GiB available "
                f"(target container memory={rec_wsl_mem / (1024**3):.1f} GiB). Close heavy apps before running."
            )

    scr_target = scratch_path if (scratch_path is not None and scratch_path.exists()) else Path.home()
    exp_target = export_path if (export_path is not None and export_path.exists()) else Path.home()
    scr_free = int(shutil.disk_usage(scr_target).free)
    exp_free = int(shutil.disk_usage(exp_target).free)

    storage_ok = True
    storage_warn: str | None = None
    for label, p in (("source/scratch", scratch_path), ("export", export_path)):
        if p is not None and is_unc_or_network_path(p):
            storage_ok = False
            storage_warn = (
                f"{label} path '{p}' is a network/UNC share. QuantLab v2.5 requires an internal NVMe or SATA 3 SSD."
            )
            break

    gpu_name = "cpu"
    gpu_uuid = "cpu"
    cc = (0, 0)
    vram_total = 0
    vram_free = 0
    driver_ver = ""
    try:
        import pynvml  # type: ignore[import-not-found]

        try:
            pynvml.nvmlInit()
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                raw_name = pynvml.nvmlDeviceGetName(handle)
                gpu_name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
                raw_uuid = pynvml.nvmlDeviceGetUUID(handle)
                gpu_uuid = raw_uuid.decode("utf-8") if isinstance(raw_uuid, bytes) else str(raw_uuid)
                raw_drv = pynvml.nvmlSystemGetDriverVersion()
                driver_ver = raw_drv.decode("utf-8") if isinstance(raw_drv, bytes) else str(raw_drv)
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                vram_total = int(mem_info.total)
                vram_free = int(mem_info.free)
                major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
                cc = (int(major), int(minor))
            finally:
                pynvml.nvmlShutdown()
        except (pynvml.NVMLError, OSError, RuntimeError, AttributeError):
            gpu_name = "cpu"
    except ImportError:
        gpu_name = "cpu"

    hw = HardwareProfile(
        gpu_name=gpu_name,
        gpu_uuid=gpu_uuid,
        compute_capability=cc,
        vram_total_bytes=vram_total,
        vram_free_bytes=vram_free,
        ram_total_bytes=ram_total,
        ram_available_bytes=eff_ram,
        shm_bytes=max(0, eff_ram // 2),
        scratch_free_bytes=scr_free,
        export_free_bytes=exp_free,
        logical_cores=logical_cores,
        is_wsl2=is_wsl2_host,
        driver_version=driver_ver,
        numerics_key=f"{gpu_uuid}:sm_{cc[0]}{cc[1]}:{driver_ver}",
    )
    return HostProbeReport(
        hardware=hw,
        wsl_vm_working_set_bytes=wsl_ws,
        recommended_wsl_memory_bytes=rec_wsl_mem,
        effective_host_ram_bytes=eff_ram,
        memory_hygiene_warning=mem_warning,
        storage_supported=storage_ok,
        storage_warning=storage_warn,
    )
