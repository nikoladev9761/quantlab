"""QuantLab Desktop Client GUI entrypoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication
from quantlab_core.requirements.planner import load_requirements_yaml

from quantlab_client.services.docker_env import default_worker_image
from quantlab_client.services.key_client import get_trusted_pubkey_hex
from quantlab_client.ui.main_window import MainWindow
from quantlab_client.ui.theme import DARK_QSS, QuantLabStyle


def _run_self_test(app: QApplication, out_path: Path | None) -> int:
    """Verify frozen --onedir GUI, bundled YAML data, and stamped Ed25519 keys."""
    win = MainWindow()
    app.processEvents()
    estimates = load_requirements_yaml("estimates.yaml")
    catalog = load_requirements_yaml("machine_catalog.yaml")
    summary = {
        "ok": True,
        "frozen": bool(getattr(sys, "frozen", False)),
        "window_title": win.windowTitle(),
        "codecs_loaded": sorted(estimates.get("codecs", {}).keys()),
        "catalog_profiles": len(catalog.get("machines", catalog.get("profiles", []))),
        "worker_image": default_worker_image(),
        "trusted_pubkeys_configured": {
            "license": get_trusted_pubkey_hex("license") is not None,
            "report": get_trusted_pubkey_hex("report") is not None,
            "release": get_trusted_pubkey_hex("release") is not None,
        },
        "report_pubkey_prefix": (get_trusted_pubkey_hex("report") or "")[:12],
        "release_pubkey_prefix": (get_trusted_pubkey_hex("release") or "")[:12],
    }
    win.close()
    payload = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")
    if sys.stdout is not None:
        sys.stdout.write(payload)
        sys.stdout.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    raw_argv = argv if argv is not None else sys.argv[1:]
    parser = argparse.ArgumentParser(prog="quantlab-client", add_help=True)
    parser.add_argument("--self-test", action="store_true", default=False)
    parser.add_argument("--self-test-out", type=Path, default=None)
    args, qt_args = parser.parse_known_args(raw_argv)

    app = QApplication([sys.argv[0], *qt_args])
    app.setStyle(QuantLabStyle("dark"))
    app.setStyleSheet(DARK_QSS)
    if args.self_test:
        return _run_self_test(app, args.self_test_out)

    win = MainWindow()
    win.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
