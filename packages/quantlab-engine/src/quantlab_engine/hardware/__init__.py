"""Hardware probing, 15s geometry microbenchmark, and live resource sampling."""

from quantlab_engine.hardware.microbench import run_geometry_probe
from quantlab_engine.hardware.probe import (
    CheckResult,
    check_fp8_dynamic_fake_quant,
    check_sysmem_fallback,
    check_vram_fraction_cap,
    probe_hardware,
    run_doctor,
)
from quantlab_engine.hardware.vram_sampler import PeakResourceSnapshot, ResourceSampler

__all__ = [
    "CheckResult",
    "PeakResourceSnapshot",
    "ResourceSampler",
    "check_fp8_dynamic_fake_quant",
    "check_sysmem_fallback",
    "check_vram_fraction_cap",
    "probe_hardware",
    "run_doctor",
    "run_geometry_probe",
]
