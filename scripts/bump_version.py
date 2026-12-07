"""Bump QuantLab workspace version across all pyproject.toml files and desktop client metadata.

Usage:
    uv run python scripts/bump_version.py patch       # 0.1.0 -> 0.1.1
    uv run python scripts/bump_version.py minor       # 0.1.0 -> 0.2.0
    uv run python scripts/bump_version.py major       # 0.1.0 -> 1.0.0
    uv run python scripts/bump_version.py 0.5.0       # Jump directly to 0.5.0
    uv run python scripts/bump_version.py minor --dry-run
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")
_PYPROJECT_VER_RE = re.compile(r'^(version\s*=\s*")(\d+\.\d+\.\d+)(")', re.MULTILINE)
_INIT_VER_RE = re.compile(r'^(__version__\s*=\s*")(\d+\.\d+\.\d+)(")', re.MULTILINE)

PYPROJECT_FILES = (
    REPO_ROOT / "pyproject.toml",
    REPO_ROOT / "apps" / "client" / "pyproject.toml",
    REPO_ROOT / "packages" / "quantlab-core" / "pyproject.toml",
    REPO_ROOT / "packages" / "quantlab-engine" / "pyproject.toml",
)
CLIENT_INIT_FILE = REPO_ROOT / "apps" / "client" / "src" / "quantlab_client" / "__init__.py"


def parse_semver(version: str) -> tuple[int, int, int]:
    match = _SEMVER_RE.match(version.strip())
    if not match:
        raise ValueError(f"Expected X.Y.Z semver (or patch/minor/major), got: {version!r}")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def read_current_version() -> str:
    root_toml = PYPROJECT_FILES[0].read_text(encoding="utf-8")
    match = _PYPROJECT_VER_RE.search(root_toml)
    if not match:
        raise RuntimeError(f"Could not find version = \"X.Y.Z\" in {PYPROJECT_FILES[0]}")
    return match.group(2)


def compute_next_version(current: str, target: str) -> str:
    major, minor, patch = parse_semver(current)
    norm = target.strip().lower()
    if norm == "patch":
        return f"{major}.{minor}.{patch + 1}"
    if norm == "minor":
        return f"{major}.{minor + 1}.0"
    if norm == "major":
        return f"{major + 1}.0.0"
    n_maj, n_min, n_pat = parse_semver(target)
    return f"{n_maj}.{n_min}.{n_pat}"


def _replace_version(path: Path, pattern: re.Pattern[str], new_version: str, *, dry_run: bool) -> bool:
    original = path.read_text(encoding="utf-8")
    updated, count = pattern.subn(rf"\g<1>{new_version}\g<3>", original, count=1)
    if count != 1:
        raise RuntimeError(f"Version pattern not found in {path}")
    if updated == original:
        return False
    if not dry_run:
        with path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(updated)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Bump or set the QuantLab workspace version (X.Y.Z).",
    )
    parser.add_argument(
        "target",
        help="One of: patch, minor, major, or an explicit X.Y.Z version (e.g. 0.2.0).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would change without modifying any files.",
    )
    parser.add_argument(
        "--allow-downgrade",
        action="store_true",
        help="Allow setting a version less than or equal to the current version.",
    )
    args = parser.parse_args(argv)

    current = read_current_version()
    new_version = compute_next_version(current, args.target)

    if not args.allow_downgrade and parse_semver(new_version) <= parse_semver(current):
        print(
            f"Error: target version {new_version} is not strictly newer than current {current}. "
            "Pass --allow-downgrade to force.",
            file=sys.stderr,
        )
        return 1

    mode_prefix = "[DRY RUN] " if args.dry_run else ""
    print(f"{mode_prefix}Bumping QuantLab version: v{current} -> v{new_version}")

    targets: list[tuple[Path, re.Pattern[str]]] = [
        *((p, _PYPROJECT_VER_RE) for p in PYPROJECT_FILES),
        (CLIENT_INIT_FILE, _INIT_VER_RE),
    ]
    for path, pat in targets:
        changed = _replace_version(path, pat, new_version, dry_run=args.dry_run)
        rel = path.relative_to(REPO_ROOT).as_posix()
        status = "would update" if (args.dry_run and changed) else ("updated" if changed else "unchanged")
        print(f"  [{status}] {rel}")

    if not args.dry_run:
        print(
            f"\nDone! Next steps in GitHub Desktop:\n"
            f"  1. Commit the updated files (e.g. 'chore: release v{new_version}')\n"
            f"  2. History -> right-click commit -> Create Tag... -> v{new_version}\n"
            f"  3. Push origin"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
