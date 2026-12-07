"""Docker Desktop, .wslconfig adaptive Host_Reserve, and worker command builder (§6.3, §8)."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from quantlab_core.requirements import (
    compute_recommended_wsl_memory_bytes,
    compute_recommended_wsl_processors,
    render_recommended_wslconfig,
)

DEFAULT_GPUCHECK_IMAGE = "quantlab-gpucheck:dev"
DEFAULT_WORKER_IMAGE = "quantlab-worker:dev"
DEFAULT_DATA_VOLUME = "quantlab-data"
STOP_TIMEOUT_SECONDS = 30
_GIB = 1024**3
_NO_WINDOW_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def default_worker_image() -> str:
    """Resolve worker image ref (env override > stamped release config > dev default)."""
    env_img = os.environ.get("QUANTLAB_WORKER_IMAGE", "").strip()
    if env_img:
        return env_img
    from quantlab_client.services.key_client import _load_embedded_pubkeys

    embedded = _load_embedded_pubkeys()
    if embedded.get("configured") is True:
        stamped_img = str(embedded.get("worker_image", "")).strip()
        if stamped_img:
            return stamped_img
    return DEFAULT_WORKER_IMAGE


def aligned_docker_shm_bytes(ram_limit_bytes: int) -> int:
    """Compute --shm-size bounded cleanly by min(16 GiB, max(1 GiB, ram_limit // 2)) (F-15)."""
    return min(16 * _GIB, max(1 * _GIB, int(ram_limit_bytes) // 2))


def pull_worker_image(
    image: str | None = None,
    *,
    timeout_s: float = 1800.0,
) -> tuple[bool, str]:
    """Pull pinned worker image via `docker pull` without blocking UI caller thread (F-15)."""
    target = image or default_worker_image()
    try:
        proc = subprocess.run(
            ["docker", "pull", target],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            creationflags=_NO_WINDOW_FLAGS,
        )
        out = (proc.stdout + "\n" + proc.stderr).strip()
        return proc.returncode == 0, out or target
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)


@dataclass(frozen=True)
class WslConfigCheck:
    """Comparison of current ~/.wslconfig against §6.3 Maximum Safe RAM policy."""

    path: Path
    exists: bool
    compliant: bool
    recommended_text: str
    current_text: str
    missing_settings: tuple[str, ...] = ()


def wslconfig_path() -> Path:
    return Path.home() / ".wslconfig"


def check_wslconfig(
    ram_total_bytes: int,
    logical_cores: int,
    *,
    path: Path | None = None,
) -> WslConfigCheck:
    """Validate ~/.wslconfig against §6.3 Host_Reserve, swap=4GB, gradual reclaim & swappiness=1."""
    cfg_path = path or wslconfig_path()
    recommended = render_recommended_wslconfig(ram_total_bytes, logical_cores)
    if not cfg_path.is_file():
        return WslConfigCheck(
            path=cfg_path,
            exists=False,
            compliant=False,
            recommended_text=recommended,
            current_text="",
            missing_settings=("file_missing",),
        )

    text = cfg_path.read_text(encoding="utf-8", errors="ignore")
    mem_gb = max(4, round(compute_recommended_wsl_memory_bytes(ram_total_bytes) / (1024**3)))
    procs = compute_recommended_wsl_processors(logical_cores)

    required_tokens = [
        f"memory={mem_gb}GB",
        f"processors={procs}",
        "swap=4GB",
        "sysctl.vm.swappiness=1",
        "autoMemoryReclaim=gradual",
        "sparseVhd=true",
    ]
    lower_text = text.replace(" ", "").lower()
    missing = tuple(tok for tok in required_tokens if tok.lower() not in lower_text)
    return WslConfigCheck(
        path=cfg_path,
        exists=True,
        compliant=(len(missing) == 0),
        recommended_text=recommended,
        current_text=text,
        missing_settings=missing,
    )


def apply_wslconfig(
    ram_total_bytes: int,
    logical_cores: int,
    *,
    path: Path | None = None,
) -> Path:
    """Write ~/.wslconfig atomically with .bak backup using §6.3 policy."""
    cfg_path = path or wslconfig_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    if cfg_path.exists():
        backup = cfg_path.with_name(cfg_path.name + ".bak")
        shutil.copy2(cfg_path, backup)
    content = render_recommended_wslconfig(ram_total_bytes, logical_cores)
    part = cfg_path.with_name(f".wslconfig.{os.getpid()}.part")
    try:
        with part.open("w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(part, cfg_path)
    finally:
        part.unlink(missing_ok=True)
    return cfg_path


def check_docker_available(timeout_s: float = 10.0) -> tuple[bool, str]:
    """Check whether Docker Desktop daemon is reachable."""
    try:
        proc = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            creationflags=_NO_WINDOW_FLAGS,
        )
        if proc.returncode == 0:
            return True, proc.stdout.strip()
        return False, proc.stderr.strip() or f"exit {proc.returncode}"
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)


def check_image_present(image: str, timeout_s: float = 10.0) -> bool:
    try:
        proc = subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            creationflags=_NO_WINDOW_FLAGS,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def run_gpucheck(image: str = DEFAULT_GPUCHECK_IMAGE, timeout_s: float = 45.0) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            ["docker", "run", "--rm", "--gpus", "all", image],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            creationflags=_NO_WINDOW_FLAGS,
        )
        out = (proc.stdout + "\n" + proc.stderr).strip()
        return proc.returncode == 0, out
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)


def run_worker_doctor(image: str = DEFAULT_WORKER_IMAGE, timeout_s: float = 120.0) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--gpus",
                "all",
                "--tmpfs",
                "/tmp/quantlab:rw,noexec,nosuid,size=2g",
                "-v",
                f"{DEFAULT_DATA_VOLUME}:/data",
                image,
                "doctor",
                "--gpu",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            creationflags=_NO_WINDOW_FLAGS,
        )
        out = (proc.stdout + "\n" + proc.stderr).strip()
        return proc.returncode == 0, out
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)


def _docker_mount_path(path: Path) -> str:
    return path.resolve().as_posix()


def build_docker_serve_cmd(
    *,
    image: str | None = None,
    source_dir: Path | None,
    export_dir: Path,
    data_volume: str = DEFAULT_DATA_VOLUME,
    ram_limit_bytes: int,
    shm_bytes: int | None = None,
    extra_mounts: Sequence[tuple[str, str, str]] = (),
    host_status_interval_s: float = 30.0,
    stop_timeout_s: int = STOP_TIMEOUT_SECONDS,
) -> list[str]:
    """Build exact §4.2 / §6.3 / §8 `docker run` command launching `quantlab serve-job`."""
    eff_image = image or default_worker_image()
    mem_gb = max(4, int(ram_limit_bytes // _GIB))
    swap_gb = mem_gb + 4
    eff_shm = aligned_docker_shm_bytes(ram_limit_bytes) if shm_bytes is None else int(shm_bytes)
    shm_gb = max(1, int(eff_shm // _GIB))

    cmd: list[str] = [
        "docker",
        "run",
        "--rm",
        "-i",
        "--stop-timeout",
        str(int(stop_timeout_s)),
        "--gpus",
        "all",
        f"--memory={mem_gb}g",
        f"--memory-swap={swap_gb}g",
        f"--shm-size={shm_gb}g",
        "--tmpfs",
        "/tmp/quantlab:rw,noexec,nosuid,size=2g",
        "-v",
        f"{data_volume}:/data",
        "-v",
        f"{_docker_mount_path(export_dir)}:/export",
    ]
    if source_dir is not None:
        cmd.extend(["-v", f"{_docker_mount_path(source_dir)}:/source:ro"])

    for host_src, container_dst, mode in extra_mounts:
        suffix = f":{mode}" if mode else ""
        cmd.extend(["-v", f"{host_src}:{container_dst}{suffix}"])

    cmd.extend(
        [
            eff_image,
            "serve-job",
            "--export-root",
            "/export",
            "--scratch-root",
            "/data",
            "--host-status-interval",
            str(host_status_interval_s),
        ]
    )
    return cmd
