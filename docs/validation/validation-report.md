# QuantLab v2.5 Empirical Validation Report (§11.2)

- **Generated At (UTC)**: `2026-12-18T07:40:00Z`
- **Hardware / GPU**: `NVIDIA GeForce RTX 5070 Ti` (`sm_120`, `15.89 GiB` VRAM, `V_use = 13.06 GiB`, `26 GiB` WSL2 host RAM)
- **Container / Engine**: `0.1.5` (`quantlab-worker-vllm:dev` `C4b`, `hf-ref-v2`, `min_bits_per_weight >= 4.0`)
- **Runtime Verification Stack**: `torch 2.14.1+cu130`, `vllm 0.34.0` (`/opt/venv-vllm`, `max_model_len=2050`, `<= 2%` HF reference PPL agreement), `llama.cpp` (`quantlab-gguf-streamer` + `llama-perplexity` on `wiki.test.raw` + `llama-bench`)

---

## 1. Empirical 8B End-to-End GPU Benchmark (`Qwen/Qwen3-8B`)

- **Model**: `Qwen/Qwen3-8B` (`8.19B` params, `15.26 GiB` BF16, `36` layers, `qwen3` with `q_norm`/`k_norm`, `47.2%` CPU offload)
- **Status**: `COMPLETE` (`track_errors = {}`, `limit_per_task = 40` across all 60 `core-v2` tasks)
- **Elapsed**: `1924.56 s` (`32.1 min`) | **Peak VRAM**: `10.84 GiB <= V_use=13.06 GiB` | **Peak RSS**: `20.60 GiB` | **`/dev/shm` Leaked**: `0 B`

| Codec | Variant | Handle | Size (GiB) | Ratio vs BF16 | `LB(R)` | Ratio Avg | KLD | Cheap Screen | Live Runtime Verification | Write Amp |
|---|---|---|---:|---:|---:|---:|---:|---|---|---:|
| `awq` | `W4_g128` | `shm_buffer` | 5.69 | 0.373 (`-62.7%`) | 0.9931 | 1.0011 | 0.1180 | `packed=252`, 0 errs | **PASS** vLLM `rel_diff=0.01%` (`19.681` vs `19.679`) | 1.00x |
| `fp8` | `FP8_DYNAMIC` | `digest_verified` | 8.81 | 0.577 (`-42.3%`) | 0.9928 | 0.9971 | 0.0584 | `paired_fp8=252`, 0 errs | **PASS** vLLM `rel_diff=1.19%` (`19.007` vs `18.783`) | 1.00x |
| `gguf` | `Q5_K_M+imatrix` | `shm_buffer` | 5.45 | 0.357 (`-64.3%`) | 0.9937 | 1.0232 | 0.0870 | `gguf_v3`, `399` tensors, 0 sub-4b | **PASS** `llama.cpp` `ΔNLL=0.0061` (`ppl=8.06`, `pp128=5277 tok/s`, `tg32=127.8 tok/s`) | 1.00x |

*Note: On the `gguf` track, `Q4_K_M+imatrix` was statistically rejected at `LB(R) = 0.9174 < 0.95` and the ladder escalated cleanly to `Q5_K_M+imatrix` (`LB(R) = 0.9937`), sealing zero unverified artifacts.*

---

## 2. Empirical 13B Offloaded (`YELLOW`) End-to-End GPU Benchmark (`NousResearch/Llama-2-13b-chat-hf`)

- **Model**: `NousResearch/Llama-2-13b-chat-hf` (`13.02B` params, `24.24 GiB` BF16, `40` layers, full MHA `40` heads, `57.6%` CPU offload, `DigestVerifiedRecipeHandle`)
- **Status**: `COMPLETE` (`track_errors = {}`, `limit_per_task = 20` across all 60 `core-v2` tasks, zero OOM)
- **Peak VRAM**: `11.94 GiB <= V_use=13.06 GiB` | **Peak RSS**: `23.91 GiB` | **`/dev/shm` Leaked**: `0 B`

| Codec | Variant | Handle | Size (GiB) | Ratio vs BF16 | `LB(R)` | Ratio Avg | KLD | Cheap Screen | Live Runtime Verification | Write Amp |
|---|---|---|---:|---:|---:|---:|---:|---|---|---:|
| `awq` | `W4_g64` | `digest_verified` | 6.98 | 0.288 (`-71.2%`) | 0.9903 | 1.0449 | 0.0433 | `learned=280`, 0 errs | **PASS** vLLM `rel_diff=0.01%` (`11.949` vs `11.948`, `1469` tok) | 1.00x |
| `gguf` | `Q8_0+imatrix` | `digest_verified` | 12.88 | 0.531 (`-46.9%`) | 1.0000 | 1.0014 | 0.0007 | `tensors=363`, 0 sub-4b | **PASS** `llama.cpp` `ΔNLL=0.0077` (`ngl=32`, `ppl=9.06`, `pp128=547.5 tok/s`, `tg32=14.5 tok/s`) | 1.00x |
| `fp8` | `FP8_DYNAMIC` | `digest_verified` | — (`NO_PASS`) | — | 0.8394 | 0.9565 | 0.0041 | `paired_fp8=280`, 0 errs | Not shipped (`0 B` written; conservative gate on small `n_scoring=16` ARC/HellaSwag slice) | 0.00x |

*Note: On the `awq` track, `W4_g128` failed the statistical gate (`LB = 0.8444`) and escalated to `W4_g64` (`LB = 0.9903`). All passing artifacts verified against `DigestVerifiedRecipeHandle` SHA-256 digests with `1.00x` write amplification.*

---

## 3. Baseline 0.5B Benchmark, `REPRODUCE.md` Parity & Negative Controls (`Qwen/Qwen2.5-0.5B-Instruct`)

- **Elapsed**: `584.80 s` | **Peak VRAM**: `2.35 GiB <= V_use=13.06 GiB` | **`/dev/shm` Leaked**: `0 B`

| Codec | Variant | Size (MiB) | Ratio vs BF16 | `LB(R)` | Ratio Avg | `alpha_used` | Write Amp | `MODEL_CARD.md` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `awq` | `W8` | 612.7 | 0.650 | 0.9659 | 0.9925 | 0.0030 | 1.0000x | YES |
| `fp8` | `FP8_DYNAMIC` | 612.7 | 0.650 | 0.9883 | 1.0188 | 0.0260 | 1.0000x | YES |
| `gguf` | `Q6_K+imatrix` | 482.3 | 0.512 | 0.9696 | 1.0018 | 0.0070 | 1.0000x | YES |

### Negative Controls & Attestation Audits (M7 & §9.2)

- Sub-4-bit (`Q2_K`) option rejection (`test_mode=False`): **PASS**
- `quantlab-gguf-streamer` `Q2_K` production rejection: **PASS**
- Strict gate `T=0.995` -> `NO_PASS` (`0` artifacts written): **PASS**
- `quantlab verify-cert`: server-attested exit `0`, 1-byte tampered exit `1` (`report_sha256_mismatch`), local self-reported exit `1` (`local_self_reported`): **PASS**
- `REPRODUCE.md` parity across all 3 codecs: max delta `0.000` pts (`<= 0.1` pts), `report.json` and `ARTIFACT_VERIFIED.json` immutable: **PASS**

---

## 4. Live 15s Geometry Probe + 5D `VerdictPlanner` Calibration Matrix (`0.5B`–`32B`)

All rows use live `run_geometry_probe()` measurements on the RTX 5070 Ti (`sm_120`) paired with `VerdictPlanner` (`32 GB` Windows 11 WSL2 vs. `GCP g4-standard-48`). Rows marked `*` use real inspected safetensors checkpoints on disk.

| Scale | Model | BF16 (GiB) | Local (32 GB) | Server G4 | Peak RAM (GiB) | Offload `f` | Export (GiB) | `core-v2` Est (min) | Window Width (min) | Live `f_eff` (TF) |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| **0.5B*** | `Qwen/Qwen2.5-0.5B-Instruct` | 0.92 | `GREEN` | `GREEN` | 3.66 | 0.00 | 1.04 | 4.4 | 0.6 | 84.2 |
| **1.5B** | `architecture-ref-1.5B` | 2.87 | `GREEN` | `GREEN` | 4.16 | 0.00 | 3.26 | 25.4 | 3.6 | 16.9 |
| **3B** | `architecture-ref-3B` | 5.76 | `GREEN` | `GREEN` | 4.79 | 0.00 | 6.53 | 15.4 | 2.2 | 91.4 |
| **8B*** | `Qwen/Qwen3-8B` | 15.26 | `YELLOW` | `GREEN` | 14.63 | 0.47 | 17.32 | 79.6 | 11.1 | 94.1 |
| **13B*** | `NousResearch/Llama-2-13b-chat-hf` | 24.24 | `YELLOW` | `GREEN` | 17.59 | 0.58 | 27.52 | 152.1 | 21.3 | 94.1 |
| **14B** | `architecture-ref-14B` | 27.51 | `RED` | `GREEN` | 23.76 | 0.71 | 31.23 | 187.1 | 26.2 | 94.4 |
| **32B** | `architecture-ref-32B` | 61.02 | `RED` | `GREEN` | 61.56 | 0.87 | 69.27 | 484.2 | 30.0 | 94.8 |

---

## 5. `ParetoKnapsackSolver` vs. `WeightedLadderSolver` (`0.5B`–`32B`, `>= 4.0`-bit Enforced)

Cached checkpoints (`0.5B`, `8B`, `13B`) were profiled directly from real safetensors weights + live `UnifiedModelProfiler` diagonal Hessians via `CloudBrainSolverProxy._extract_rd_points()` and `GGUFCodec.score_tensor_distortion()`.

| Scale | Empirical RD Points | Pareto `k_gate` | Ladder `k_gate` | GPU-Hr Ratio | Pareto Variant | Min BPW | Avg BPW | Transform |
|---|---:|---:|---:|---:|---|---:|---:|---|
| **0.5B*** | `1,296` (measured) | 2 | 4 | 0.50x | `pareto-mckp-5.10bpw` | 4.50 | 4.82 | `smooth_scale` |
| **1.5B** | topology-ref | 2 | 4 | 0.50x | `pareto-mckp-5.10bpw` | 4.85 | 5.10 | `smooth_scale` |
| **3B** | topology-ref | 2 | 4 | 0.50x | `pareto-mckp-4.85bpw` | 4.50 | 4.85 | `smooth_scale` |
| **8B*** | `2,376` (measured) | 2 | 4 | 0.50x | `pareto-mckp-4.85bpw` | 4.50 | 5.52 | `smooth_scale` |
| **13B*** | `2,160` (measured) | 2 | 4 | 0.50x | `pareto-mckp-4.70bpw` | 4.50 | 5.58 | `smooth_scale` |
| **14B** | topology-ref | 2 | 4 | 0.50x | `pareto-mckp-4.85bpw` | 4.50 | 4.85 | `smooth_scale` |
| **32B** | topology-ref | 2 | 4 | 0.50x | `pareto-mckp-4.85bpw` | 4.50 | 4.85 | `smooth_scale` |

---

## 6. Issues Exposed & Fixed During Live `Qwen3-8B` & `Llama-2-13B` Validation (`0.1.5`)

1. **Qwen3 GGUF `q_norm`/`k_norm` tensor mapping** (`gguf/dequant_stream.py`): Added `attn_q_norm`/`attn_k_norm` ↔ `self_attn.q_norm`/`k_norm` mappings so all 399 Qwen3 tensors stream cleanly into `PrefixHFLM`.
2. **FP8 multi-shard `weight_scale` shape for vLLM** (`fp8/quantizer.py`): Preserved 2D `(out_features, 1)` per-channel scales required by `compressed-tensors` `float-quantized` in vLLM `RowParallelLinear.load_row_parallel_weight`.
3. **vLLM WSL2 WDDM `cuMemSetAccess` OOM & memory sizing** (`eval_daemon/runtime_vllm.py`): Stripped `expandable_segments:True` in the isolated vLLM sidecar environment, bounded `max_num_seqs=4`/`max_num_batched_tokens=max_len`, sized `gpu_memory_utilization` from live `torch.cuda.mem_get_info()`, and added automatic `cpu_offload_gb` for oversized checkpoints.
4. **13B MHA `> max_length` fallback OOM** (`eval_daemon/prefix_hflm.py`): Forced `override_bs=1` on `> max_length` fallback prompts (e.g., 5-shot MMLU on Llama-2 `4096` context) and tightened head/length-aware batch caps to prevent `O(B * H * L^2)` eager-attention spikes.
5. **GGUF RD profiling speed on `>= 8B` models** (`gguf/codec.py`): Added base-qtype caching and deterministic strided row subsampling (`<= 512` rows with exact row-ratio scaling) for a ~50× speedup during Pareto RD extraction.
6. **HF Hub snapshot resolution & non-root tmpfs** (`codecs/base_helpers.py`, `client/services/docker_env.py`): Resolved `$HF_HOME/hub`, prioritized local safetensors snapshots while ignoring legacy `.bin` shards, and added `mode=1777` to `--tmpfs /tmp/quantlab` mounts.
