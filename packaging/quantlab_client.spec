# -*- mode: python ; coding: utf-8 -*-
# QuantLab Desktop Client PyInstaller --onedir specification (LGPL-3.0 compliant)
# NEVER switch to --onefile: LGPL-3.0 requires dynamic Qt/PySide6 shared library relinking.

import os
from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent
CLIENT_SRC = ROOT / "apps" / "client" / "src"
CORE_SRC = ROOT / "packages" / "quantlab-core" / "src"
PUBKEYS_SRC = Path(
    os.environ.get(
        "QUANTLAB_EMBEDDED_PUBKEYS_JSON",
        str(CLIENT_SRC / "quantlab_client" / "services" / "embedded_pubkeys.json"),
    )
)
BUILD_VERSION_SRC = Path(
    os.environ.get(
        "QUANTLAB_BUILD_VERSION_FILE",
        str(CLIENT_SRC / "quantlab_client" / "services" / "build_version.txt"),
    )
)

a = Analysis(
    [str(CLIENT_SRC / "quantlab_client" / "app.py")],
    pathex=[str(CLIENT_SRC), str(CORE_SRC)],
    binaries=[],
    datas=[
        (str(ROOT / "LICENSE"), "."),
        (str(ROOT / "NOTICE"), "."),
        (str(PUBKEYS_SRC), "quantlab_client/services"),
        (str(BUILD_VERSION_SRC), "quantlab_client/services"),
        (str(CORE_SRC / "quantlab_core" / "requirements" / "estimates.yaml"), "quantlab_core/requirements"),
        (str(CORE_SRC / "quantlab_core" / "requirements" / "machine_catalog.yaml"), "quantlab_core/requirements"),
        (str(CORE_SRC / "quantlab_core" / "report" / "templates"), "quantlab_core/report/templates"),
    ],
    hiddenimports=[
        "quantlab_core",
        "quantlab_core.report",
        "quantlab_core.licenses",
        "quantlab_client",
        "quantlab_client.services",
        "quantlab_client.services.key_client",
        "quantlab_client.services.update_client",
        "quantlab_client.ui",
        "PySide6.QtCore",
        "PySide6.QtGui",
        "PySide6.QtWidgets",
        "httpx",
        "keyring",
        "cryptography",
        "psutil",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["torch", "transformers", "vllm", "quantlab_pareto", "quantlab_pareto_core"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="quantlab-client",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=os.environ.get("QUANTLAB_PYI_CONSOLE", "").strip() == "1",
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="quantlab-client",
)
