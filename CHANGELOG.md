# Changelog

All notable changes to QuantLab are documented in this file.

## [0.1.0] - 2026-12-07

### Highlights
- **Core Statistical Quality Gate (`quantlab-core`):** Strict `>= 4.0` bits-per-weight production precision floor, Empirical-Bernstein & paired stratified bootstrap gate (`GateKernel`), 5D resource `PipelineDAGKernel`, hardware planner, offline Ed25519 certificate verification, and SPDX license/notice propagation.
- **Optimization Engine (`quantlab-engine`):** Single-pass `UnifiedModelProfiler`, CPU/PCIe-offloaded `PersistentEvalDaemon`, plain-English Topic Exam workbench, and modular codec plugins (`fp8`, `gguf`, `awq`, `nvfp4`) validated empirically on CUDA 13 (`sm_120` RTX 5070 Ti) with `llama.cpp`, `transformers`, and `vLLM 0.34.0`.
- **Desktop Client (`quantlab-client`):** PySide6 GUI distributed strictly as LGPL-3.0 dynamically linked `--onedir` bundles (`quantlab-client.exe` / `quantlab-client`) with First-Run Environment Setup Wizard, sealed report attestation viewer, `--self-test` frozen binary verification, build-time stamped Ed25519 public keys, and anti-downgrade updater.
- **Containers & CI/CD:** Reproducible CUDA 13 `quantlab-worker`, `quantlab-worker-vllm`, and `quantlab-gpucheck` images published to GHCR, plus automated GitHub Actions linting, hexagonal `import-linter` contract enforcement, formal 28-mutation reconciler verification, and cross-OS PyInstaller `--onedir` smoke tests.
