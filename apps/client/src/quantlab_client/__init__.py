"""QuantLab PySide6 desktop client."""

from __future__ import annotations

import importlib.metadata
import os
import subprocess
from pathlib import Path

__version__ = "0.1.0"

_BUILD_VERSION_FILE = Path(__file__).resolve().parent / "services" / "build_version.txt"


def _read_git_latest_tag() -> str | None:
    """Return latest Git tag (without leading 'v') if running inside a Git checkout."""
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        proc = subprocess.run(
            ["git", "tag", "-l", "--sort=-v:refname"],
            cwd=str(Path(__file__).resolve().parent),
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
            creationflags=flags,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                tag = line.strip().lstrip("v")
                if tag:
                    return tag
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def get_app_version() -> str:
    """Resolve desktop client version from env, stamped build version, Git tag, or metadata."""
    env_ver = os.environ.get("QUANTLAB_APP_VERSION", "").strip().lstrip("v")
    if env_ver:
        return env_ver

    if _BUILD_VERSION_FILE.is_file():
        try:
            stamped = _BUILD_VERSION_FILE.read_text(encoding="utf-8").strip().lstrip("v")
            if stamped:
                return stamped
        except OSError:
            pass

    git_tag = _read_git_latest_tag()
    if git_tag:
        return git_tag

    try:
        return importlib.metadata.version("quantlab-client")
    except importlib.metadata.PackageNotFoundError:
        return __version__


__all__ = ["__version__", "get_app_version"]
