# QuantLab v2.5 Validation Study Report (§11.2)

- **Generated At (UTC)**: `2026-12-04T02:03:34.511779+00:00`
- **Hardware / GPU**: `NVIDIA GeForce RTX 5070 Ti` (`sm_120`, `15.89 GiB` VRAM)
- **Container / Engine**: `0.1.0` (`hf-ref-v2`, `min_bits_per_weight >= 4.0`)

## 1. Empirical RTX 5070 Ti End-to-End Benchmark (`Qwen/Qwen2.5-0.5B-Instruct`)

- **Elapsed**: `584.80 s` | **Peak VRAM**: `2.35 GiB` <= `V_use=13.06 GiB` | **`/dev/shm` Leaked**: `0 B`

| Codec | Variant | Size (MiB) | Ratio vs BF16 | `LB(R)` | Ratio Avg | `alpha_used` | Write Amp | `MODEL_CARD.md` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `awq` | `W8` | 612.7 | 0.650 | 0.9659 | 0.9925 | 0.0030 | 1.0000x | YES |
| `fp8` | `FP8_DYNAMIC` | 612.7 | 0.650 | 0.9883 | 1.0188 | 0.0260 | 1.0000x | YES |
| `gguf` | `Q6_K+imatrix` | 482.3 | 0.512 | 0.9696 | 1.0018 | 0.0070 | 1.0000x | YES |

### Negative Controls (M7 & §9.2)

- Sub-4-bit (`Q2_K`) option rejection (`test_mode=False`): **PASS**
- `quantlab-gguf-streamer` `Q2_K` production rejection: **PASS**
- Strict gate `T=0.995` -> `NO_PASS` (`0` artifacts written): **PASS**

## 2. Live 15s Geometry Probe + 5D `VerdictPlanner` Calibration Matrix (`0.5B`–`32B`)

All rows below use live `run_geometry_probe()` measurements on the RTX 5070 Ti (`sm_120`) for exact `(H, I, V, O)` dimensions paired with `VerdictPlanner` (`32 GB` Windows 11 WSL2 vs. `GCP g4-standard-48`).

| Scale | BF16 (GiB) | Local (32 GB) | Server G4 | AWQ RAM (GiB) | Offload `f` | Export (GiB) | Scratch (GiB) | `core-v2` Est (min) | Window Width (min) |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| **0.5B** | 0.9 | `GREEN` | `GREEN` | 3.66 | 0.00 | 1.1 | 0.23 | 4.0 | 0.6 |
| **1.5B** | 2.9 | `GREEN` | `GREEN` | 4.16 | 0.00 | 3.3 | 0.23 | 8.5 | 1.2 |
| **3B** | 5.8 | `GREEN` | `GREEN` | 4.79 | 0.00 | 6.5 | 0.23 | 16.2 | 2.3 |
| **8B** | 15.0 | `GREEN` | `GREEN` | 13.48 | 0.43 | 17.0 | 0.23 | 78.0 | 10.9 |
| **13B** | 24.2 | `YELLOW` | `GREEN` | 17.59 | 0.58 | 27.5 | 0.23 | 149.9 | 21.0 |
| **14B** | 27.5 | `YELLOW` | `GREEN` | 23.76 | 0.71 | 31.2 | 0.23 | 186.8 | 26.2 |
| **32B** | 61.0 | `RED` | `GREEN` | 61.56 | 0.87 | 69.3 | 0.23 | 466.8 | 30.0 |

## 3. ParetoKnapsackSolver vs. WeightedLadderSolver (`0.5B`–`32B`, `>= 4.0`-bit Enforced)

| Scale | Pareto `k_gate` | Ladder `k_gate` | GPU-Hr Ratio | Pareto Variant | Min BPW | Avg BPW | Transform |
|---|---:|---:|---:|---|---:|---:|---|
| **0.5B** | 2 | 4 | 0.50x | `pareto-mckp-4.95bpw` | 4.50 | 4.95 | `smooth_scale` |
| **1.5B** | 2 | 4 | 0.50x | `pareto-mckp-4.95bpw` | 4.85 | 4.95 | `smooth_scale` |
| **3B** | 2 | 4 | 0.50x | `pareto-mckp-4.70bpw` | 4.50 | 4.69 | `smooth_scale` |
| **8B** | 2 | 4 | 0.50x | `pareto-mckp-4.70bpw` | 4.50 | 4.67 | `smooth_scale` |
| **13B** | 2 | 4 | 0.50x | `pareto-mckp-4.70bpw` | 4.50 | 4.70 | `smooth_scale` |
| **14B** | 2 | 4 | 0.50x | `pareto-mckp-4.70bpw` | 4.50 | 4.72 | `smooth_scale` |
| **32B** | 2 | 4 | 0.50x | `pareto-mckp-4.70bpw` | 4.50 | 4.70 | `smooth_scale` |
