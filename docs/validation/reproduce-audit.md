# Independent `REPRODUCE.md` & `quantlab verify-cert` Audit

- **Generated At (UTC)**: `2026-12-04T02:03:34.511779+00:00`
- **Source Model**: `Qwen/Qwen2.5-0.5B-Instruct` (`988,065,536` bytes)
- **GPU**: `NVIDIA GeForce RTX 5070 Ti` (`sm_120`)

## `REPRODUCE.md` Subprocess Parity (`quantlab eval-candidate` vs Pipeline Gate)

| Codec | Variant | Max `|Δacc|` | `<= 0.1` pt (`0.001`) | `report.json` Immutable | Seal Immutable |
|---|---|---:|---|---|---|
| `awq` | `W8` | `0.000000` | PASS | PASS | PASS |
| `fp8` | `FP8_DYNAMIC` | `0.000000` | PASS | PASS | PASS |
| `gguf` | `Q6_K+imatrix` | `0.000000` | PASS | PASS | PASS |

## `quantlab verify-cert` Ed25519 Certificate Audit

| Case | Exit Code | Code | Expected |
|---|---:|---|---|
| Server-Attested Report (`--verify-files`) | 0 | `ok` | PASS (`0`, `ok`) |
| 1-Byte Tampered Report | 1 | `report_sha256_mismatch` | REJECT (`1`) |
| Local Self-Reported Report | 1 | `local_self_reported` | REJECT (`1`, `local_self_reported`) |
