"""Verified gate constants matching architecture_v2.md §2.4 verbatim."""

GATE_CONSTANTS: dict[str, object] = {
    "min_bits_per_weight": 4.0,          # Hard 4-bit precision floor; 2-bit/3-bit banned in production
    "bootstrap_resamples": 10_000,
    "bootstrap_seed": 0,
    "min_informative_tasks": 2,
    "chance_margin": 0.10,
    "split_id": "split-v1",
    "qualification_fraction": 0.20,
    "split_seed": 20261124,
    "futility_blocks": (0.15, 0.35, 0.65, 1.00),
    "futility_eb_delta": 1e-4,
}
