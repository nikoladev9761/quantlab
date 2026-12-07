"""Public GitHub latest-commit release notes fetcher strictly scoped to the public quantlab repo."""

from __future__ import annotations

from dataclasses import dataclass

import httpx

from quantlab_client import get_app_version

PUBLIC_GITHUB_OWNER = "nikoladev9761"
PUBLIC_GITHUB_REPO = "quantlab"
PUBLIC_COMMITS_API_URL = (
    f"https://api.github.com/repos/{PUBLIC_GITHUB_OWNER}/{PUBLIC_GITHUB_REPO}/commits"
)
PUBLIC_TAGS_API_URL = (
    f"https://api.github.com/repos/{PUBLIC_GITHUB_OWNER}/{PUBLIC_GITHUB_REPO}/tags"
)


@dataclass(frozen=True)
class LatestCommitNote:
    """Latest commit caption and description from the public quantlab GitHub repository."""

    sha_short: str
    date: str
    caption: str
    description: str
    html_url: str = ""
    latest_version: str = ""


def parse_commit_message(message: str) -> tuple[str, str]:
    """Split a Git commit message into (caption, description)."""
    cleaned = message.replace("\r\n", "\n").strip()
    if not cleaned:
        return ("", "")
    lines = cleaned.split("\n", 1)
    caption = lines[0].strip()
    description = lines[1].strip() if len(lines) > 1 else ""
    return caption, description


def fetch_latest_public_commit(*, timeout_s: float = 5.0) -> LatestCommitNote:
    """Fetch the latest commit strictly from the public quantlab GitHub repo (unauthenticated)."""
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": f"QuantLab-Desktop/{get_app_version()}",
    }
    resp = httpx.get(
        PUBLIC_COMMITS_API_URL,
        params={"per_page": 1},
        headers=headers,
        timeout=timeout_s,
    )
    resp.raise_for_status()
    items = resp.json()
    if not isinstance(items, list) or not items:
        raise ValueError("No commits returned from GitHub API")

    latest_ver = ""
    try:
        tag_resp = httpx.get(
            PUBLIC_TAGS_API_URL,
            params={"per_page": 1},
            headers=headers,
            timeout=timeout_s,
        )
        if tag_resp.status_code == 200:
            tags = tag_resp.json()
            if isinstance(tags, list) and tags:
                raw_tag = str(tags[0].get("name") or "").strip()
                if raw_tag:
                    latest_ver = raw_tag if raw_tag.startswith("v") else f"v{raw_tag}"
    except (httpx.HTTPError, ValueError):
        latest_ver = ""

    entry = items[0]
    commit = entry.get("commit") or {}
    raw_msg = str(commit.get("message") or "")
    caption, description = parse_commit_message(raw_msg)
    author = commit.get("author") or commit.get("committer") or {}
    raw_date = str(author.get("date") or "")
    date_str = raw_date[:10] if len(raw_date) >= 10 else ""
    sha_short = str(entry.get("sha") or "")[:7]
    html_url = str(entry.get("html_url") or "")

    return LatestCommitNote(
        sha_short=sha_short,
        date=date_str,
        caption=caption,
        description=description,
        html_url=html_url,
        latest_version=latest_ver,
    )


__all__ = [
    "PUBLIC_COMMITS_API_URL",
    "PUBLIC_GITHUB_OWNER",
    "PUBLIC_GITHUB_REPO",
    "LatestCommitNote",
    "fetch_latest_public_commit",
    "parse_commit_message",
]
