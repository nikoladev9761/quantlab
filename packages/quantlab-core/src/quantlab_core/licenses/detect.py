"""Model license & NOTICE file detector from local HF checkpoint directories (§1.4)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from quantlab_core.licenses.allowlist import is_license_allowlisted

_YAML_LICENSE_RE = re.compile(r"^license:\s*([^\r\n#]+)", re.MULTILINE | re.IGNORECASE)


@dataclass(frozen=True)
class LicenseDetectionResult:
    spdx_id: str
    allowlisted: bool
    license_files: tuple[str, ...]
    notice_files: tuple[str, ...]
    source: str


def _infer_spdx_from_text(text: str) -> str:
    low = text.lower()
    if "apache license" in low and "version 2.0" in low:
        return "apache-2.0"
    if "mit license" in low or "permission is hereby granted, free of charge" in low:
        return "mit"
    if "llama 3.1 community license" in low:
        return "llama3.1"
    if "llama 3 community license" in low:
        return "llama3"
    if "qwen" in low and "license" in low:
        return "qwen"
    if "gemma" in low and "terms of use" in low:
        return "gemma"
    return "custom"


def detect_model_license(model_dir: Path) -> LicenseDetectionResult:
    """Inspect LICENSE*, NOTICE*, README.md frontmatter, and config.json without loading weights."""
    if not model_dir.exists() or not model_dir.is_dir():
        return LicenseDetectionResult(
            spdx_id="unknown",
            allowlisted=False,
            license_files=(),
            notice_files=(),
            source="missing_dir",
        )

    license_files: list[str] = []
    notice_files: list[str] = []
    root_resolved = model_dir.resolve()
    for child in sorted(model_dir.iterdir()):
        if child.is_symlink() or not child.is_file():
            continue
        try:
            if not child.resolve().is_relative_to(root_resolved):
                continue
        except OSError:
            continue
        upper = child.name.upper()
        if upper.startswith(("LICENSE", "COPYING")):
            license_files.append(child.name)
        elif upper.startswith("NOTICE"):
            notice_files.append(child.name)

    spdx_id = "unknown"
    source = "none"

    readme = model_dir / "README.md"
    if readme.is_file():
        text = readme.read_text(encoding="utf-8", errors="replace")
        if text.startswith("---"):
            parts = text.split("---", 2)
            if len(parts) >= 3:
                match = _YAML_LICENSE_RE.search(parts[1])
                if match:
                    spdx_id = match.group(1).strip().strip("\"'")
                    source = "README.md"

    if spdx_id == "unknown":
        cfg_path = model_dir / "config.json"
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(cfg, dict) and cfg.get("license"):
                    spdx_id = str(cfg["license"]).strip()
                    source = "config.json"
            except (OSError, ValueError, TypeError):
                spdx_id = "unknown"

    if spdx_id == "unknown" and license_files:
        first_lic = model_dir / license_files[0]
        spdx_id = _infer_spdx_from_text(first_lic.read_text(encoding="utf-8", errors="replace"))
        source = license_files[0]

    return LicenseDetectionResult(
        spdx_id=spdx_id,
        allowlisted=is_license_allowlisted(spdx_id),
        license_files=tuple(license_files),
        notice_files=tuple(notice_files),
        source=source,
    )
