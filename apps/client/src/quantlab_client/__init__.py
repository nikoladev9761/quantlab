"""QuantLab PySide6 desktop client."""

from __future__ import annotations

import importlib.metadata

__version__ = "0.1.0"


def get_app_version() -> str:
    """Resolve desktop client version matching GitHub tag / package metadata."""
    try:
        return importlib.metadata.version("quantlab-client")
    except importlib.metadata.PackageNotFoundError:
        return __version__


__all__ = ["__version__", "get_app_version"]
