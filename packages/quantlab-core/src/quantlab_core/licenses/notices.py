"""Upstream LICENSE / NOTICE propagation and QuantLab NOTICE emission (§1.4, §8)."""

from __future__ import annotations

import shutil
from pathlib import Path

from quantlab_core.licenses.allowlist import LGPL3_QT_NOTICE_TEXT
from quantlab_core.licenses.detect import detect_model_license


def propagate_license_and_notices(
    source_dir: Path,
    dest_dir: Path,
    *,
    include_lgpl_qt_notice: bool = False,
) -> list[Path]:
    """Copy upstream LICENSE* / NOTICE* files to dest_dir without overwriting existing files."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    if source_dir.exists() and source_dir.is_dir():
        root_resolved = source_dir.resolve()
        info = detect_model_license(source_dir)
        for fname in (*info.license_files, *info.notice_files):
            src = source_dir / fname
            dst = dest_dir / fname
            if src.is_symlink() or not src.is_file() or dst.exists():
                continue
            try:
                if not src.resolve().is_relative_to(root_resolved):
                    continue
            except OSError:
                continue
            shutil.copy2(src, dst)
            written.append(dst)

    if include_lgpl_qt_notice:
        notice_path = dest_dir / "QUANTLAB_NOTICE.txt"
        if not notice_path.exists():
            notice_path.write_text(LGPL3_QT_NOTICE_TEXT, encoding="utf-8")
            written.append(notice_path)

    return written
