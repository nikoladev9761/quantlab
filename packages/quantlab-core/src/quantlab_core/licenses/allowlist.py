"""License allowlist and LGPL-3.0 Qt/PySide6 NOTICE text (§1.4, §7.2, §8)."""

from __future__ import annotations

ALLOWLISTED_SPDX_LICENSES: frozenset[str] = frozenset(
    {
        "apache-2.0",
        "mit",
        "bsd-2-clause",
        "bsd-3-clause",
        "isc",
        "cc0-1.0",
        "unlicense",
        "llama3",
        "llama3.1",
        "llama3.2",
        "llama3.3",
        "qwen",
        "qwen-research",
        "gemma",
        "mistral",
    }
)

LGPL3_QT_NOTICE_TEXT = """QuantLab Desktop Client Notice (Apache-2.0 & LGPL-3.0)
=========================================================

QuantLab (`quantlab-core`, `quantlab-engine`, `quantlab-client`) is licensed
under the Apache License, Version 2.0.

QuantLab Desktop Client dynamically links against Qt 6 / PySide6, which are
licensed under the GNU Lesser General Public License, Version 3.0 (LGPL-3.0).
In compliance with LGPL-3.0:
1. The desktop application is distributed strictly as an `--onedir` directory
   bundle (never a single-file static executable) so users can inspect, replace,
   or relink the Qt / PySide6 shared libraries.
2. Exact mirrored Qt / PySide6 source archives (`lgpl-qt-pyside6-sources-<version>.tar.gz`)
   corresponding to each release are archived alongside the installer in the
   release distribution pipeline.
"""


def is_license_allowlisted(spdx_id: str | None) -> bool:
    """Return True if an SPDX or well-known model license identifier is allowlisted."""
    if not spdx_id:
        return False
    return spdx_id.strip().lower() in ALLOWLISTED_SPDX_LICENSES
