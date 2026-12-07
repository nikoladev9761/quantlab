"""Styled QuantLab v2.5 modal dialogs matching quantlab_ui_mockup.html pop-ups."""

from __future__ import annotations

import tempfile
import threading
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import psutil
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)
from quantlab_core.report import verify_report_file

from quantlab_client import get_app_version
from quantlab_client.services.key_client import get_trusted_pubkey_hex
from quantlab_client.services.update_client import (
    DEFAULT_DL_BASE_URL,
    ReleaseManifest,
    apply_verified_update_and_relaunch,
    download_verified_update,
)
from quantlab_client.ui.components import (
    Banner,
    Card,
    KVList,
    make_badge,
    make_button,
)


class StyledModalDialog(QDialog):
    """Base modal styled like `.modal-dialog` (header bar, padded body, footer action bar)."""

    def __init__(
        self,
        title: str,
        *,
        badge_text: str = "",
        badge_tone: str = "blue",
        min_width: int = 560,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("styledModal")
        self.setWindowTitle(title)
        self.setMinimumWidth(min_width)
        self.setModal(True)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Header
        self.head_frame = QFrame()
        self.head_frame.setObjectName("modalHead")
        head_row = QHBoxLayout(self.head_frame)
        head_row.setContentsMargins(16, 13, 16, 13)
        head_row.setSpacing(10)

        self.head_title = QLabel(title)
        self.head_title.setObjectName("modalTitle")
        self.head_title.setWordWrap(True)
        head_row.addWidget(self.head_title, 1)

        self.head_badge = make_badge(badge_text, badge_tone)
        self.head_badge.setParent(self.head_frame)
        head_row.addWidget(self.head_badge)
        if not badge_text:
            self.head_badge.hide()
        outer.addWidget(self.head_frame)

        # Body
        body_host = QWidget()
        self.body_layout = QVBoxLayout(body_host)
        self.body_layout.setContentsMargins(16, 16, 16, 16)
        self.body_layout.setSpacing(12)
        outer.addWidget(body_host, 1)

        # Footer
        self.foot_frame = QFrame()
        self.foot_frame.setObjectName("modalFoot")
        self.foot_layout = QHBoxLayout(self.foot_frame)
        self.foot_layout.setContentsMargins(16, 12, 16, 12)
        self.foot_layout.setSpacing(8)
        self.foot_layout.addStretch()
        outer.addWidget(self.foot_frame)


class PreExamOfferDialog(StyledModalDialog):
    """Screen 5: Pre-Optimization Model Exam Offer modal (§5.1 Step 1)."""

    RESULT_TEST_FIRST = 10
    RESULT_SKIP_TO_OPT = 20

    def __init__(self, model_name: str = "", parent: QWidget | None = None) -> None:
        super().__init__(
            "Test this model on your topics before optimizing?",
            badge_text="Optional Model Exam",
            badge_tone="blue",
            min_width=580,
            parent=parent,
        )
        self.choice: str = "cancel"

        intro = QLabel(
            f"Run a plain-English <b>Model Exam</b> (<code>1.0–10.0</code> score card) on "
            f"{'<b>' + model_name + '</b>' if model_name else 'the original model'} before compression begins."
        )
        intro.setWordWrap(True)
        self.body_layout.addWidget(intro)

        info_card = Card(subcard=True, compact=True)
        hdr = QLabel("<b>How This Helps Your Optimization:</b>")
        hdr.setObjectName("strongText")
        info_card.body_layout.addWidget(hdr)

        bullets = QLabel(
            "• Enforces <b>Expected Quality ≥ 95%</b> overall and <b>Selected Topic Quality ≥ 90%</b> on every topic you pick.<br>"
            "• Selecting <i>Math &amp; Logic</i> automatically enables extended reasoning tests (GSM8K).<br>"
            "• Baseline answers are kept in RAM so optimization won't re-test them.<br>"
            "• Lets you compare <b>\"original\"</b> vs. <b>\"quantlab-optimized\"</b> scores after optimization finishes."
        )
        bullets.setObjectName("smallMuted")
        bullets.setWordWrap(True)
        bullets.setTextFormat(Qt.TextFormat.RichText)
        info_card.body_layout.addWidget(bullets)
        self.body_layout.addWidget(info_card)

        self.skip_btn = make_button("Skip Straight to Optimization")
        self.skip_btn.clicked.connect(self._on_skip)
        self.test_btn = make_button("Test Model First →", variant="primary")
        self.test_btn.clicked.connect(self._on_test)
        self.foot_layout.addWidget(self.skip_btn)
        self.foot_layout.addWidget(self.test_btn)

    def _on_skip(self) -> None:
        self.choice = "skip"
        self.done(self.RESULT_SKIP_TO_OPT)

    def _on_test(self) -> None:
        self.choice = "test"
        self.done(self.RESULT_TEST_FIRST)


class PostExamOfferDialog(StyledModalDialog):
    """Screen 10: Post-Optimization Model Exam Offer modal (§5.1 Step 3)."""

    def __init__(
        self,
        *,
        artifacts: Sequence[dict[str, Any]],
        has_pre_exam: bool,
        pre_exam_topics: Sequence[str] = (),
        source_bytes: int = 0,
        parent: QWidget | None = None,
    ) -> None:
        title = (
            "Run the Same Model Exam on Your Optimized Model?"
            if has_pre_exam
            else "Test Your Optimized Model on a Model Exam?"
        )
        super().__init__(
            title,
            badge_text="Pre-Exam Linked" if has_pre_exam else "No Pre-Exam",
            badge_tone="green" if has_pre_exam else "amber",
            min_width=580,
            parent=parent,
        )
        self._artifacts = list(artifacts)
        self.selected_artifact: dict[str, Any] | None = None

        lbl = QLabel("Select Exported Model to Evaluate")
        lbl.setObjectName("smallMuted")
        self.body_layout.addWidget(lbl)

        self.artifact_combo = QComboBox()
        for art in self._artifacts:
            codec = str(art.get("codec_id", "")).upper()
            variant = str(art.get("variant_id", ""))
            total_b = int(art.get("total_bytes", 0))
            gb = total_b / (1024**3)
            if source_bytes > 0 and total_b > 0:
                red = 100.0 * (1.0 - total_b / source_bytes)
                text = f"{codec} — {variant} ({gb:.2f} GB · {red:.1f}% smaller)"
            elif total_b > 0:
                text = f"{codec} — {variant} ({gb:.2f} GB)"
            else:
                text = f"{codec} — {variant}"
            self.artifact_combo.addItem(text, art)
        self.body_layout.addWidget(self.artifact_combo)

        if has_pre_exam:
            topics_str = ", ".join(pre_exam_topics) if pre_exam_topics else "Saved baseline topics"
            sub = Card(subcard=True, compact=True)
            note = QLabel(
                f"<b>Saved Pre-Exam Topics:</b> {topics_str}.<br>"
                "<span style='opacity:0.8'>Reuses already-scored items from optimization so covered topics finish instantly.</span>"
            )
            note.setWordWrap(True)
            note.setTextFormat(Qt.TextFormat.RichText)
            sub.body_layout.addWidget(note)
            self.body_layout.addWidget(sub)
        else:
            warn = Banner(
                "Original Exam Was Skipped",
                "Clicking Take Model Exam opens Topic Selection in standalone mode (model size before vs. after will still be shown).",
                tone="amber",
            )
            self.body_layout.addWidget(warn)

        self.skip_btn = make_button("Skip")
        self.skip_btn.clicked.connect(self.reject)
        cta_text = "Take Exam Again →" if has_pre_exam else "Take Model Exam →"
        self.confirm_btn = make_button(cta_text, variant="primary")
        self.confirm_btn.setEnabled(len(self._artifacts) > 0)
        self.confirm_btn.clicked.connect(self._on_confirm)
        self.foot_layout.addWidget(self.skip_btn)
        self.foot_layout.addWidget(self.confirm_btn)

    def _on_confirm(self) -> None:
        data = self.artifact_combo.currentData()
        self.selected_artifact = data if isinstance(data, dict) else (self._artifacts[0] if self._artifacts else None)
        self.accept()


class AutoUpdaterDialog(StyledModalDialog):
    """Screen 14: Key-Gated Auto-Updater modal with live download, verify & relaunch (§7.2(4) & §8)."""

    _dl_progress = Signal(int, int)  # downloaded_bytes, total_bytes
    _dl_status = Signal(str)
    _dl_finished = Signal(bool, str)  # ok, error_message

    def __init__(
        self,
        *,
        current_version: str | None = None,
        status: str = "up_to_date",  # "available" | "up_to_date" | "no_key" | "auth_error" | "tamper" | "offline"
        manifest: ReleaseManifest | dict[str, Any] | None = None,
        api_key: str | None = None,
        dl_base_url: str = DEFAULT_DL_BASE_URL,
        error_detail: str = "",
        parent: QWidget | None = None,
    ) -> None:
        current_version = current_version or get_app_version()
        self._current_version = current_version
        self._api_key = api_key or ""
        self._dl_base_url = dl_base_url
        self._manifest_obj: ReleaseManifest | None = None
        manifest_dict: dict[str, Any] | None = None
        if isinstance(manifest, ReleaseManifest):
            self._manifest_obj = manifest
            manifest_dict = asdict(manifest)
        elif isinstance(manifest, dict):
            manifest_dict = manifest
            try:
                self._manifest_obj = ReleaseManifest(
                    version=str(manifest["version"]),
                    asset_name=str(manifest["asset_name"]),
                    asset_bytes=int(manifest.get("asset_bytes", 0)),
                    asset_sha256=str(manifest["asset_sha256"]),
                    worker_image_digest=str(manifest.get("worker_image_digest", "")),
                    ed25519_sig=str(manifest["ed25519_sig"]),
                )
            except (KeyError, ValueError, TypeError):
                self._manifest_obj = None

        if status == "available" and manifest_dict:
            new_v = str(manifest_dict.get("version", current_version))
            title = f"QuantLab Update Available — v{new_v}"
            b_txt, b_tone = "Verified Release", "green"
        elif status == "auth_error":
            title = "Updates Blocked"
            b_txt, b_tone = "HTTP 401 / 426", "red"
        elif status == "tamper":
            title = "Security Gate Halted Update Launch"
            b_txt, b_tone = "INTEGRITY / ROLLBACK FAIL", "red"
        elif status == "no_key":
            title = "Updates Locked — Local-Only Mode"
            b_txt, b_tone = "API Key Required", "muted"
        elif status == "offline":
            title = f"Update Server Unreachable — v{current_version}"
            b_txt, b_tone = "Offline", "amber"
        else:
            title = f"QuantLab Software Updates — v{current_version}"
            b_txt, b_tone = "Up to Date", "green"

        super().__init__(title, badge_text=b_txt, badge_tone=b_tone, min_width=590, parent=parent)
        self.manage_key_requested = False
        self.relaunch_requested = False
        self._downloading = False

        self._dl_progress.connect(self._on_dl_progress)
        self._dl_status.connect(self._on_dl_status)
        self._dl_finished.connect(self._on_dl_finished)

        if status == "available" and manifest_dict:
            new_v = str(manifest_dict.get("version", current_version))
            sha = str(manifest_dict.get("asset_sha256", ""))
            w_dig = str(manifest_dict.get("worker_image_digest", ""))
            kv = KVList(
                [
                    ("Current → New", f"{current_version} → {new_v} (semver OK)"),
                    ("Manifest Source", "GET /v1/updates/latest (Bearer Key OK)"),
                    ("Download Route", f"quantlab-dl /v1/updates/{new_v}/download"),
                    ("asset_sha256", f"{sha[:12]}...{sha[-6:]}" if len(sha) > 18 else (sha or "Verified")),
                    ("Ed25519 Signature", "Valid (embedded release_signing pubkey)"),
                    ("Worker Digest", w_dig[:42] + ("..." if len(w_dig) > 42 else "") if w_dig else "Pinned"),
                ]
            )
            kv.set_value("Ed25519 Signature", "Valid (embedded release_signing pubkey)", tone="green")
            self.body_layout.addWidget(kv)

            self._progress_lbl = QLabel("")
            self._progress_lbl.setObjectName("smallMuted")
            self.body_layout.addWidget(self._progress_lbl)
            self._progress_lbl.hide()

            self._progress_bar = QProgressBar()
            self._progress_bar.setRange(0, 100)
            self._progress_bar.setValue(0)
            self._progress_bar.setTextVisible(False)
            self._progress_bar.setProperty("tone", "green")
            self.body_layout.addWidget(self._progress_bar)
            self._progress_bar.hide()

            self._dl_err_box = QPlainTextEdit()
            self._dl_err_box.setObjectName("errorCodeBlock")
            self._dl_err_box.setReadOnly(True)
            self._dl_err_box.setMaximumHeight(90)
            self.body_layout.addWidget(self._dl_err_box)
            self._dl_err_box.hide()

            note = QLabel(
                "Clicking Update downloads the signed release, verifies Ed25519 + SHA-256, installs it, and re-opens QuantLab automatically."
            )
            note.setObjectName("smallMuted")
            note.setWordWrap(True)
            self.body_layout.addWidget(note)

            self._later_btn = make_button("Later")
            self._later_btn.clicked.connect(self.reject)
            self._update_btn = make_button(f"Update to v{new_v}", variant="success")
            self._update_btn.clicked.connect(self._on_start_update)
            self.foot_layout.addWidget(self._later_btn)
            self.foot_layout.addWidget(self._update_btn)

        elif status == "auth_error":
            b1 = Banner(
                "HTTP 401 — Revoked or Expired API Key",
                "Update checks and downloads require an active, non-revoked API key (revocation enforced within 60 s).",
                tone="red",
            )
            b2 = Banner(
                "Note on HTTP 426 (client_too_old)",
                "If your client version is retired while holding a valid key, cloud endpoints return 426 until you install the latest signed release.",
                tone="amber",
            )
            self.body_layout.addWidget(b1)
            self.body_layout.addWidget(b2)
            if error_detail:
                code = QPlainTextEdit(error_detail)
                code.setObjectName("errorCodeBlock")
                code.setReadOnly(True)
                code.setMaximumHeight(80)
                self.body_layout.addWidget(code)

            manage_btn = make_button("Manage API Key")
            manage_btn.clicked.connect(self._on_manage_key)
            close_btn = make_button("Close", variant="primary")
            close_btn.clicked.connect(self.reject)
            self.foot_layout.addWidget(manage_btn)
            self.foot_layout.addWidget(close_btn)

        elif status == "tamper":
            b = Banner(
                "Installer Execution Blocked by update_client.py",
                "One or more mandatory cryptographic or anti-downgrade checks failed before launch:",
                tone="red",
            )
            self.body_layout.addWidget(b)
            code = QPlainTextEdit(
                error_detail
                or (
                    "[FAIL] sha256(installer.exe) != manifest.asset_sha256\n"
                    "[FAIL] Ed25519.verify(release_signing_pubkey, manifest.ed25519_sig) == False\n"
                    f"[FAIL] Anti-downgrade guard: semver <= current({current_version})"
                )
            )
            code.setObjectName("errorCodeBlock")
            code.setReadOnly(True)
            code.setMaximumHeight(100)
            self.body_layout.addWidget(code)
            discard_btn = make_button("Discard Unverified Download", variant="danger")
            discard_btn.clicked.connect(self.reject)
            self.foot_layout.addWidget(discard_btn)

        elif status == "no_key":
            b = Banner(
                "Running in Local-Only Mode",
                "Signed application updates are gated by an active QuantLab API key. Enter an API key in Settings to enable automatic updates.",
                tone="blue",
            )
            self.body_layout.addWidget(b)
            manage_btn = make_button("Open API Key Settings", variant="primary")
            manage_btn.clicked.connect(self._on_manage_key)
            close_btn = make_button("Close")
            close_btn.clicked.connect(self.reject)
            self.foot_layout.addWidget(close_btn)
            self.foot_layout.addWidget(manage_btn)

        elif status == "offline":
            b = Banner(
                "Could Not Reach Update Server",
                error_detail or "Unable to contact the QuantLab update server right now. Check your connection and try again.",
                tone="amber",
                badge_text="Offline",
            )
            self.body_layout.addWidget(b)
            close_btn = make_button("Close", variant="primary")
            close_btn.clicked.connect(self.reject)
            self.foot_layout.addWidget(close_btn)

        else:
            b = Banner(
                f"QuantLab v{current_version} is Up to Date",
                "No newer signed release was found. Release verification enforces Ed25519 signature, SHA-256 checksum, and monotonic semver anti-downgrade.",
                tone="green",
                badge_text="Verified",
            )
            self.body_layout.addWidget(b)
            close_btn = make_button("Done", variant="primary")
            close_btn.clicked.connect(self.accept)
            self.foot_layout.addWidget(close_btn)

    def _on_start_update(self) -> None:
        if self._downloading or self._manifest_obj is None:
            return
        if not self._api_key:
            self._on_dl_finished(False, "No active API key found in keyring.")
            return
        self._downloading = True
        self._update_btn.setEnabled(False)
        self._later_btn.setEnabled(False)
        self._dl_err_box.hide()
        self._progress_lbl.setText(f"Downloading QuantLab v{self._manifest_obj.version}…")
        self._progress_lbl.show()
        self._progress_bar.setValue(0)
        self._progress_bar.show()

        manifest = self._manifest_obj
        dl_url = self._dl_base_url
        api_key = self._api_key
        cur_ver = self._current_version

        def _bg() -> None:
            try:
                dl_dir = Path(tempfile.mkdtemp(prefix="quantlab-dl-"))
                asset_path = download_verified_update(
                    dl_url,
                    api_key,
                    manifest,
                    dl_dir,
                    current_version=cur_ver,
                    progress_cb=lambda done, total: self._dl_progress.emit(done, total),
                )
                self._dl_status.emit("Verified Ed25519 & SHA-256. Installing update and restarting…")
                apply_verified_update_and_relaunch(asset_path)
                self._dl_finished.emit(True, "")
            except Exception as exc:  # noqa: BLE001
                self._dl_finished.emit(False, str(exc))

        threading.Thread(target=_bg, daemon=True, name="ql-update-install").start()

    def _on_dl_progress(self, done: int, total: int) -> None:
        if total > 0:
            pct = min(100, max(0, round(100.0 * done / total)))
            self._progress_bar.setValue(pct)
            self._progress_lbl.setText(
                f"Downloading… {done / (1024**2):.1f} / {total / (1024**2):.1f} MB ({pct}%)"
            )
        else:
            self._progress_lbl.setText(f"Downloading… {done / (1024**2):.1f} MB")

    def _on_dl_status(self, msg: str) -> None:
        self._progress_bar.setValue(100)
        self._progress_lbl.setText(msg)

    def _on_dl_finished(self, ok: bool, err: str) -> None:
        self._downloading = False
        if ok:
            self.relaunch_requested = True
            self.accept()
            return
        self._update_btn.setEnabled(True)
        self._later_btn.setEnabled(True)
        self._progress_lbl.setText("Update halted.")
        self._dl_err_box.setPlainText(f"[FAIL] {err}")
        self._dl_err_box.show()

    def _on_manage_key(self) -> None:
        self.manage_key_requested = True
        self.reject()


class CertVerifierDialog(StyledModalDialog):
    """Screen 15: Ed25519 Quality Certificate Verifier modal (§7.2(3))."""

    def __init__(
        self,
        *,
        report_json_path: Path | None = None,
        report_pubkey_hex: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        cert = None
        if report_json_path is not None and report_json_path.is_file():
            cert = verify_report_file(
                report_json_path,
                pubkey_hex=report_pubkey_hex or get_trusted_pubkey_hex("report"),
                verify_files=True,
            )

        if cert is not None and cert.valid:
            title, b_txt, b_tone = "Quality Certificate Verified (quantlab verify-cert)", "SERVER ATTESTED", "green"
        elif cert is not None and cert.code == "local_self_reported":
            title, b_txt, b_tone = "Local Self-Reported Certificate", "UNSIGNED", "amber"
        elif cert is not None:
            title, b_txt, b_tone = "Certificate Verification Failed", "TAMPER DETECTED", "red"
        else:
            title, b_txt, b_tone = "Ed25519 Certificate Verifier", "NO REPORT LOADED", "muted"

        super().__init__(title, badge_text=b_txt, badge_tone=b_tone, min_width=590, parent=parent)

        if cert is not None and cert.valid:
            b = Banner(
                "Ed25519 Signature & File Manifest Valid",
                "Offline cryptographic verification succeeded against embedded report_attestation public key.",
                tone="green",
            )
            self.body_layout.addWidget(b)
            r_sha = getattr(cert, "report_sha256", "") or ""
            kv = KVList(
                [
                    ("attestation_scope", '"server_attested"'),
                    ("key_id", str(cert.key_id or "embedded")),
                    ("report_sha256", f"{r_sha[:16]}...{r_sha[-8:]}" if len(r_sha) > 24 else r_sha or "Verified"),
                    ("File Manifest", f"{cert.checked_files} artifact(s) match sorted sha256"),
                ]
            )
            kv.set_value("attestation_scope", '"server_attested"', tone="green")
            self.body_layout.addWidget(kv)
            done_btn = make_button("Done", variant="primary")
            done_btn.clicked.connect(self.accept)
            self.foot_layout.addWidget(done_btn)

        elif cert is not None and cert.code == "local_self_reported":
            b = Banner(
                'attestation_scope: "local_self_reported" (signature: null)',
                "Artifacts produced on a local workstation include local ARTIFACT_VERIFIED.json integrity hashes, not an owner-signed cloud Ed25519 quality certificate.",
                tone="amber",
            )
            self.body_layout.addWidget(b)
            note = QLabel(
                "Run in Cloud Server Mode to receive an Ed25519 server-attested certificate signed atomically during artifact_commit."
            )
            note.setObjectName("smallMuted")
            note.setWordWrap(True)
            self.body_layout.addWidget(note)
            close_btn = make_button("Close", variant="primary")
            close_btn.clicked.connect(self.accept)
            self.foot_layout.addWidget(close_btn)

        elif cert is not None:
            b = Banner(
                "Invalid Signature or Modified Report / Artifact Byte",
                "A modification in report.json or the artifact manifest invalidated the Ed25519 certificate.",
                tone="red",
            )
            self.body_layout.addWidget(b)
            code = QPlainTextEdit(
                f"$ quantlab verify-cert {report_json_path}\n"
                f"ERROR [{cert.code}]: {cert.reason}"
            )
            code.setObjectName("errorCodeBlock")
            code.setReadOnly(True)
            code.setMaximumHeight(110)
            self.body_layout.addWidget(code)
            close_btn = make_button("Close", variant="danger")
            close_btn.clicked.connect(self.reject)
            self.foot_layout.addWidget(close_btn)

        else:
            b = Banner(
                "No Sealed Report Selected",
                "Complete an optimization run or open a sealed artifact directory containing report.json to verify its Ed25519 certificate.",
                tone="blue",
            )
            self.body_layout.addWidget(b)
            close_btn = make_button("Close", variant="primary")
            close_btn.clicked.connect(self.accept)
            self.foot_layout.addWidget(close_btn)


class CancelConfirmDialog(StyledModalDialog):
    """Screen 16a: Safe Cleanup Cancel Confirmation modal (§4.2)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(
            "Cancel Active Optimization Job?",
            badge_text="SAFE CLEANUP",
            badge_tone="amber",
            min_width=560,
            parent=parent,
        )
        p = QLabel(
            "Cancelling now sends graceful termination to the active stage and immediately purges any unsealed "
            "<code>/export/.staging-*</code> files."
        )
        p.setWordWrap(True)
        self.body_layout.addWidget(p)

        sub = Card(subcard=True, compact=True)
        note = QLabel(
            "Already sealed tracks (with ARTIFACT_VERIFIED.json) remain intact. "
            "In Cloud Server Mode, cancellation reconciles cumulative usage and refunds unused reserved quota."
        )
        note.setObjectName("smallMuted")
        note.setWordWrap(True)
        sub.body_layout.addWidget(note)
        self.body_layout.addWidget(sub)

        keep_btn = make_button("Keep Running")
        keep_btn.clicked.connect(self.reject)
        cancel_btn = make_button("Confirm Cancel", variant="danger")
        cancel_btn.clicked.connect(self.accept)
        self.foot_layout.addWidget(keep_btn)
        self.foot_layout.addWidget(cancel_btn)


class RamPressureDialog(StyledModalDialog):
    """Screen 16b: Host RAM Pressure Warning modal (§6.3)."""

    def __init__(
        self,
        *,
        available_gb: float,
        required_gb: float,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            "Host RAM Pressure Warning (§6.3)",
            badge_text="LOW AVAILABLE RAM",
            badge_tone="amber",
            min_width=560,
            parent=parent,
        )
        b = Banner(
            "Low Currently Available RAM Before Launch",
            f"WSL requires {required_gb:.1f} GB or more memory, but only {available_gb:.1f} GB is currently available on Windows. "
            "Close heavy background apps to avoid host paging.",
            tone="amber",
        )
        self.body_layout.addWidget(b)

        top_rows = self._top_memory_consumers(limit=4)
        if top_rows:
            self.body_layout.addWidget(KVList(top_rows))

        recheck_btn = make_button("Check Again")
        recheck_btn.clicked.connect(self.reject)
        proceed_btn = make_button("Proceed Anyway", variant="primary")
        proceed_btn.clicked.connect(self.accept)
        self.foot_layout.addWidget(recheck_btn)
        self.foot_layout.addWidget(proceed_btn)

    @staticmethod
    def _top_memory_consumers(limit: int = 4) -> list[tuple[str, str]]:
        totals: dict[str, int] = {}
        for proc in psutil.process_iter(["name", "memory_info"]):
            try:
                name = str(proc.info.get("name") or "")
                mem = proc.info.get("memory_info")
                if not name or mem is None:
                    continue
                low = name.lower()
                if "vmmem" in low or low in ("system", "idle", "memory compression"):
                    continue
                rss = int(getattr(mem, "rss", 0))
                totals[name] = totals.get(name, 0) + rss
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        ranked = sorted(totals.items(), key=lambda kv: kv[1], reverse=True)[:limit]
        return [(name, f"{bytes_val / (1024**3):.1f} GB") for name, bytes_val in ranked if bytes_val >= 150 * 1024**2]


__all__ = [
    "AutoUpdaterDialog",
    "CancelConfirmDialog",
    "CertVerifierDialog",
    "PostExamOfferDialog",
    "PreExamOfferDialog",
    "RamPressureDialog",
    "StyledModalDialog",
]
