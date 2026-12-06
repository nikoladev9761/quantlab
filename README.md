# QuantLab

Modular, zero-waste LLM quantization and evaluation workspace licensed under **Apache-2.0**.

## Packages & Apps

- `packages/quantlab-core` (`quantlab-core`): Pure Python + NumPy IR, statistical `GateKernel` (`>= 4.0` bpw production floor, Empirical-Bernstein & paired stratified bootstrap), 5D `PipelineDAGKernel`, hardware planner, Ed25519 certificate verification, and license/notice propagation.
- `packages/quantlab-engine` (`quantlab-engine`): Unified model profiler, CPU/PCIe-offloaded `PersistentEvalDaemon`, topic exam runner, modular codec plugins (`fp8`, `gguf`, `awq`, `nvfp4`), and `quantlab` CLI.
- `apps/client` (`quantlab-client`): PySide6 desktop GUI (`--onedir` LGPL-3.0 dynamically linked distribution) with local Docker runner, topic exam workbench, sealed report verifier, and Ed25519-verified updater.
- `docker/`: CUDA 13.0 `quantlab-worker`, `quantlab-worker-vllm`, and `quantlab-gpucheck` Dockerfiles.
- `docs/validation/`: Reproducible validation study report, audit log, and data.

## Development

```bash
uv sync --all-packages --extra gui
uv run ruff check
uv run lint-imports
QT_QPA_PLATFORM=offscreen uv run pytest tests/unit -q -k "not test_m5_models"
```

## License & Third-Party Notices

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for third-party attributions including PySide6 / Qt 6 (LGPL-3.0 dynamic `--onedir` distribution) and `llama.cpp` / `ggml` (MIT).
