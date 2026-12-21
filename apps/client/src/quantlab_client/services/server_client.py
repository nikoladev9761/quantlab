"""Cloud API client for remote optimize, exam_only, 2-phase uploads, quotas & quantlab-dl (§5.1, §7)."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import httpx

_UPLOAD_CHUNK_BYTES = 4 * 1024 * 1024
_DOWNLOAD_CHUNK_BYTES = 4 * 1024 * 1024
_STREAM_TIMEOUT = httpx.Timeout(connect=30.0, read=900.0, write=900.0, pool=30.0)

_MODEL_UPLOAD_SUFFIXES = (
    ".json",
    ".safetensors",
    ".model",
    ".txt",
    ".tiktoken",
    ".vocab",
    ".merges",
)


def _derive_dl_base_url(api_base_url: str) -> str:
    env_dl = os.environ.get("QUANTLAB_DL_BASE_URL", "").strip()
    if env_dl:
        return env_dl.rstrip("/")
    clean = api_base_url.rstrip("/")
    if "quantlab-api" in clean:
        return clean.replace("quantlab-api", "quantlab-dl", 1)
    if "://api." in clean:
        return clean.replace("://api.", "://dl.", 1)
    return clean


def _streaming_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_UPLOAD_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class ServerClient:
    """HTTP client for quantlab-api and quantlab-dl control & data-plane endpoints."""

    def __init__(
        self,
        api_base_url: str,
        api_key: str,
        *,
        dl_base_url: str | None = None,
        client_version: str = "0.1.5",
        timeout_s: float = 30.0,
        client: httpx.Client | None = None,
        dl_client: httpx.Client | None = None,
    ) -> None:
        self.api_base_url = api_base_url.rstrip("/")
        self.dl_base_url = (dl_base_url.rstrip("/") if dl_base_url else _derive_dl_base_url(api_base_url))
        self.api_key = api_key
        self.client_version = client_version
        self.timeout_s = timeout_s
        self._client = client
        self._dl_client = dl_client or client

    def _headers(self, idempotency_key: str | None = None) -> dict[str, str]:
        hdrs = {
            "Authorization": f"Bearer {self.api_key}",
            "X-QuantLab-Client-Version": self.client_version,
        }
        if idempotency_key:
            hdrs["Idempotency-Key"] = idempotency_key
        return hdrs

    def _api_request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        headers = self._headers(kwargs.pop("idempotency_key", None))
        extra_hdrs = kwargs.pop("headers", None)
        if extra_hdrs:
            headers.update(extra_hdrs)
        timeout = kwargs.pop("timeout", self.timeout_s)
        url = f"{self.api_base_url}{path}" if self.api_base_url else path
        if self._client is not None:
            resp = self._client.request(method, url, headers=headers, **kwargs)
        else:
            resp = httpx.request(method, url, headers=headers, timeout=timeout, **kwargs)
        resp.raise_for_status()
        return resp

    def fetch_quotas(self) -> dict[str, Any]:
        """Fetch live key tier, monthly limits, and consumption via POST /v1/keys/verify."""
        resp = self._api_request("POST", "/v1/keys/verify")
        return dict(resp.json())

    def create_upload(
        self,
        files: Sequence[Path],
        *,
        idempotency_key: str,
    ) -> dict[str, Any]:
        """Phase 1 of 2-phase upload: register files & obtain signed URLs / write grants."""
        file_specs = []
        for p in files:
            path = Path(p)
            file_specs.append(
                {
                    "filename": path.name,
                    "expected_bytes": int(path.stat().st_size),
                    "expected_sha256": _streaming_sha256(path),
                }
            )
        if not file_specs:
            raise ValueError("No upload files provided")
        body: dict[str, Any] = (
            {"files": file_specs}
            if len(file_specs) > 1
            else dict(file_specs[0])
        )
        resp = self._api_request(
            "POST",
            "/v1/uploads",
            json=body,
            idempotency_key=idempotency_key,
        )
        return dict(resp.json())

    def upload_file_entry(
        self,
        entry: dict[str, Any],
        file_path: Path,
        *,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> None:
        """Stream a single model file to GCS signed URL (or API proxy fallback)."""
        path = Path(file_path)
        total = int(path.stat().st_size)

        def _iter_chunks() -> Iterator[bytes]:
            sent = 0
            with path.open("rb") as fh:
                while True:
                    chunk = fh.read(_UPLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    sent += len(chunk)
                    if progress_cb is not None:
                        progress_cb(sent, total)
                    yield chunk

        signed_url = entry.get("signed_url")
        if signed_url:
            hdrs = {"Content-Length": str(total)}
            signed_hdrs = entry.get("signed_headers")
            if isinstance(signed_hdrs, dict):
                hdrs.update({str(k): str(v) for k, v in signed_hdrs.items()})
            resp = httpx.put(
                str(signed_url),
                content=_iter_chunks(),
                headers=hdrs,
                timeout=_STREAM_TIMEOUT,
            )
            resp.raise_for_status()
            return

        content_path = str(entry["upload_content_path"])
        self._api_request(
            "PUT",
            content_path,
            content=_iter_chunks(),
            headers={"Content-Length": str(total)},
            timeout=_STREAM_TIMEOUT,
        )

    def complete_upload(self, upload_id: str) -> dict[str, Any]:
        """Phase 2 of 2-phase upload: verify object sizes & SHA-256 digests on server."""
        resp = self._api_request("POST", f"/v1/uploads/{upload_id}/complete")
        return dict(resp.json())

    def upload_model_dir(
        self,
        model_dir: Path,
        *,
        idempotency_key: str,
        progress_cb: Callable[[str, int, int], None] | None = None,
    ) -> str:
        """Upload all model weights & metadata files in model_dir via 2-phase /v1/uploads."""
        root = Path(model_dir)
        files = sorted(
            fp
            for fp in root.iterdir()
            if fp.is_file() and fp.suffix.lower() in _MODEL_UPLOAD_SUFFIXES
        )
        if not files:
            raise ValueError(f"No uploadable model files found in {root}")

        created = self.create_upload(files, idempotency_key=idempotency_key)
        upload_id = str(created["upload_id"])
        entries = list(created.get("files") or [])
        if not entries:
            entries = [
                {
                    "filename": files[0].name,
                    "signed_url": created.get("signed_url"),
                    "signed_headers": created.get("signed_headers"),
                    "upload_content_path": created["upload_content_path"],
                }
            ]
        by_name = {f.name: f for f in files}
        for entry in entries:
            fname = str(entry.get("filename") or files[0].name)
            fpath = by_name[fname]

            def _cb(sent: int, total: int, _fn: str = fname) -> None:
                if progress_cb is not None:
                    progress_cb(_fn, sent, total)

            self.upload_file_entry(entry, fpath, progress_cb=_cb)

        self.complete_upload(upload_id)
        return upload_id

    def submit_job(self, payload: dict[str, Any], *, idempotency_key: str) -> dict[str, Any]:
        resp = self._api_request(
            "POST",
            "/v1/jobs",
            json=payload,
            idempotency_key=idempotency_key,
        )
        return dict(resp.json())

    def submit_exam_job(
        self,
        *,
        exam_target: dict[str, Any],
        exam_spec: dict[str, Any],
        idempotency_key: str,
        source_hf_repo: str | None = None,
        source_upload_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "job_kind": "exam_only",
            "exam_target": dict(exam_target),
            "gate_policy": {"exam_spec": dict(exam_spec)},
        }
        if source_hf_repo:
            payload["source_hf_repo"] = source_hf_repo
        if source_upload_id:
            payload["source_upload_id"] = source_upload_id
        return self.submit_job(payload, idempotency_key=idempotency_key)

    def get_job(self, job_id: str) -> dict[str, Any]:
        resp = self._api_request("GET", f"/v1/jobs/{job_id}")
        return dict(resp.json())

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        resp = self._api_request("POST", f"/v1/jobs/{job_id}/cancel")
        return dict(resp.json())

    def fetch_artifact_report(self, artifact_id: str) -> dict[str, Any]:
        path = f"/v1/artifacts/{artifact_id}/report"
        url = f"{self.dl_base_url}{path}" if self.dl_base_url else path
        headers = self._headers()
        if self._dl_client is not None:
            resp = self._dl_client.get(url, headers=headers)
        else:
            resp = httpx.get(url, headers=headers, timeout=self.timeout_s)
        resp.raise_for_status()
        return dict(resp.json())

    def download_artifact(
        self,
        artifact_id: str,
        dest_dir: Path,
        *,
        filename: str | None = None,
        progress_cb: Callable[[int], None] | None = None,
    ) -> tuple[Path, dict[str, Any], str]:
        """Stream artifact + server-attested Ed25519 report from quantlab-dl to dest_dir."""
        out_dir = Path(dest_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        report = self.fetch_artifact_report(artifact_id)
        (out_dir / "report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
        )
        codec_id = str(report.get("codec_id", "gguf"))
        default_name = f"model.{codec_id}" if codec_id == "gguf" else f"{artifact_id}.tar.gz"
        dst_file = out_dir / (filename or default_name)

        path = f"/v1/artifacts/{artifact_id}/download"
        url = f"{self.dl_base_url}{path}" if self.dl_base_url else path
        headers = self._headers()
        hasher = hashlib.sha256()
        downloaded = 0

        if self._dl_client is not None:
            with self._dl_client.stream("GET", url, headers=headers) as resp:
                resp.raise_for_status()
                with dst_file.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=_DOWNLOAD_CHUNK_BYTES):
                        fh.write(chunk)
                        hasher.update(chunk)
                        downloaded += len(chunk)
                        if progress_cb is not None:
                            progress_cb(downloaded)
        else:
            with httpx.stream("GET", url, headers=headers, timeout=_STREAM_TIMEOUT) as resp:
                resp.raise_for_status()
                with dst_file.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=_DOWNLOAD_CHUNK_BYTES):
                        fh.write(chunk)
                        hasher.update(chunk)
                        downloaded += len(chunk)
                        if progress_cb is not None:
                            progress_cb(downloaded)

        return dst_file, report, hasher.hexdigest()
