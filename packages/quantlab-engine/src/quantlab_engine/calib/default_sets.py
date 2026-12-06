"""Deterministic calibration & wiki.test.raw KLD text sets shared across profiler and codecs."""

from __future__ import annotations

from pathlib import Path

_BUNDLED_CALIB_TEXTS: list[str] = [
    "Quantum mechanics describes physical properties at atomic and subatomic scales through wavefunctions and operators.",
    "In computer science, dynamic programming solves overlapping subproblems by caching optimal solutions to smaller instances.",
    "Linear algebra studies vector spaces, eigenvalues, orthogonal decompositions, and linear mappings across finite dimensions.",
    "Classical thermodynamics relates heat, work, entropy, and free energy in macroscopic equilibrium systems.",
    "Modern compiler backends perform register allocation via graph coloring and instruction scheduling to minimize pipeline stalls.",
    "Macroeconomic monetary policy balances price stability, employment levels, and long-term capital investment incentives.",
    "Cellular respiration converts biochemical energy from nutrients into adenosine triphosphate across mitochondrial membranes.",
    "Constitutional law interprets statutory authority, judicial precedent, and enumerated procedural rights across jurisdictions.",
] * 4

_BUNDLED_KLD_TEXTS: list[str] = [
    (
        "History records that navigational astronomy enabled oceanic trade routes long before satellite positioning existed. "
        "Calculating latitude from solar declination required accurate ephemeris tables and horizon sextants calibrated carefully."
    ),
    (
        "Distributed consensus protocols tolerate crash and network partitions by replicating state machines across quorum nodes. "
        "Safety ensures that committed log entries never diverge even when leaders experience transient network delays."
    ),
    (
        "Organic synthesis constructs complex carbon frameworks through selective oxidation, reduction, and catalytic cross-coupling. "
        "Protecting sensitive functional groups prevents unintended side reactions during multi-step pharmaceutical preparation."
    ),
    (
        "Operating systems isolate process virtual address spaces using multi-level page tables and hardware translation lookaside buffers. "
        "Sequential memory streaming avoids cache thrashing and reduces storage amplification on solid-state drives."
    ),
]


def load_default_calibration_texts(
    *,
    num_samples: int = 32,
    data_dir: Path | None = None,
) -> list[str]:
    """Return deterministic calibration snippets (from cached wikitext or offline fallback)."""
    if data_dir is not None:
        custom = data_dir / "calib_default.txt"
        if custom.exists():
            lines = [ln.strip() for ln in custom.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                return lines[:num_samples]
    return list(_BUNDLED_CALIB_TEXTS[:num_samples])


def load_kld_reference_texts(*, data_dir: Path | None = None) -> list[str]:
    """Return disjoint reference text chunks (wiki.test.raw compatible) for KLD measurement."""
    if data_dir is not None:
        wiki = data_dir / "wiki.test.raw"
        if wiki.exists():
            raw = wiki.read_text(encoding="utf-8")
            chunks = [raw[i : i + 1024] for i in range(0, min(len(raw), 16384), 1024) if raw[i : i + 1024].strip()]
            if chunks:
                return chunks
    return list(_BUNDLED_KLD_TEXTS)
