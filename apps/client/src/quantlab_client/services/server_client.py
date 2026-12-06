"""Cloud API client scaffold for remote optimize and exam_only jobs (§5.1, §7)."""

from __future__ import annotations

from typing import Any

import httpx


class ServerClient:
    """HTTP client for quantlab-api control endpoints."""

    def __init__(self, api_base_url: str, api_key: str, *, timeout_s: float = 15.0) -> None:
        self.api_base_url = api_base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s

    def _headers(self, idempotency_key: str | None = None) -> dict[str, str]:
        hdrs = {"Authorization": f"Bearer {self.api_key}"}
        if idempotency_key:
            hdrs["Idempotency-Key"] = idempotency_key
        return hdrs

    def submit_job(self, payload: dict[str, Any], *, idempotency_key: str) -> dict[str, Any]:
        resp = httpx.post(
            f"{self.api_base_url}/v1/jobs",
            json=payload,
            headers=self._headers(idempotency_key),
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        return dict(resp.json())

    def get_job(self, job_id: str) -> dict[str, Any]:
        resp = httpx.get(
            f"{self.api_base_url}/v1/jobs/{job_id}",
            headers=self._headers(),
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        return dict(resp.json())

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        resp = httpx.post(
            f"{self.api_base_url}/v1/jobs/{job_id}/cancel",
            headers=self._headers(),
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        return dict(resp.json())
