# QuantLab v2.5 Compatibility Matrix (`doctor`)

- **Status**: `PASS`
- **GPU**: `NVIDIA GeForce RTX 5070 Ti` (`sm_120`)
- **Driver / CUDA**: `616.92` / `13.0`
- **PyTorch**: `2.14.1+cu130` (archs: `sm_75, sm_80, sm_86, sm_90, sm_100, sm_120`)
- **RAM / `/dev/shm`**: `25.44 GiB` / `16.00 GiB`

| Check | Result | Detail |
|---|---|---|
| `posix_fadvise_dontneed` | **PASS** | POSIX_FADV_DONTNEED available |
| `llama_cpp_binaries` | **PASS** | All 5 llama.cpp + quantlab-gguf-streamer binaries present |
| `libggml_cffi_bridge` | **PASS** | Loaded /opt/llama.cpp/lib/libggml-base.so, /opt/llama.cpp/lib/libggml-cpu.so, /opt/llama.cpp/lib/libggml.so; Q4_K row256=144 B |
| `no_private_pareto_in_public_image` | **PASS** | Public image excludes private pareto packages |
| `cuda_and_sm120` | **PASS** | gpu=NVIDIA GeForce RTX 5070 Ti cc=sm_120 torch=2.14.1+cu130 archs=['sm_75', 'sm_80', 'sm_86', 'sm_90', 'sm_100', 'sm_120'] |
| `vram_fraction_cap` | **PASS** | §6.1 V_use cap enforced via set_per_process_memory_fraction (VRAM_CAP_ENFORCED frac=0.8219 over=0.9219) |
| `sysmem_fallback_disabled` | **WARN** | WDDM/WSL2 allows uncapped CUDA sysmem fallback even with NVIDIA App 'Prefer no fallback'; mitigated by QuantLab §6.1 V_use memory-fraction cap (verified PASS) |
| `fp8_dynamic_fake_quant` | **PASS** | Verified 14 F8_E4M3 linear layers, BF16 lm_head, non-dequantized GPU load (max |Δlogit|=0.0508) |
