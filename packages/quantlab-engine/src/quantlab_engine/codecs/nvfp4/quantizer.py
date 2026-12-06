"""Blackwell sm_120 NVFP4 (FP4 E2M1 + micro-block FP8 E4M3 scales) quantizer (M8)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from quantlab_core.ir import GateIntegrityError, ModelTopology
from safetensors import safe_open

from quantlab_engine.arch_adapters import is_moe_router_tensor, is_vision_or_projector_tensor
from quantlab_engine.codecs.base_helpers import (
    MAX_SHARD_BYTES_4GIB,
    ShardedSafetensorsWriter,
    copy_model_non_weight_files,
    iter_safetensors_layers,
    os_replace_with_retry,
    tensor_sha256,
)

NVFP4_GROUP_SIZE = 16
NVFP4_MAX = 6.0
FP8_E4M3_MAX = 448.0

NVFP4_E2M1_POSITIVE: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
NVFP4_E2M1_TABLE: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

NVFP4_IGNORE_SUBSTRINGS: tuple[str, ...] = (
    "lm_head",
    "embed_tokens",
    "norm",
    "router",
    "gate.weight",
)


def is_nvfp4_quantizable_tensor(name: str, ignore_patterns: tuple[str, ...] = ()) -> bool:
    """Return True if tensor is a quantizable decoder linear weight (excludes vision & routers)."""
    if not name.endswith(".weight"):
        return False
    if is_moe_router_tensor(name) or is_vision_or_projector_tensor(name):
        return False
    if "layers." not in name and ".h." not in name and "blocks." not in name:
        return False
    for pat in NVFP4_IGNORE_SUBSTRINGS + ignore_patterns:
        clean = pat.removeprefix("re:.*").removesuffix(".*")
        if clean and clean in name:
            return False
    return True


def quantize_tensor_nvfp4(
    weight: Any,
    *,
    group_size: int = NVFP4_GROUP_SIZE,
) -> tuple[Any, Any, Any, Any]:
    """Quantize a weight tensor to packed FP4 E2M1 (uint8) + micro-block FP8 E4M3 scales.

    Returns: (weight_packed_u8, weight_scale_fp8, global_scale_f32, dequant_bf16)
    """
    import torch

    orig_shape = tuple(int(d) for d in weight.shape)
    if weight.ndim < 2 or weight.shape[-1] == 0:
        w_bf16 = weight.detach().to(torch.bfloat16)
        return (
            torch.zeros(1, dtype=torch.uint8, device=weight.device),
            torch.ones(1, dtype=torch.float8_e4m3fn, device=weight.device),
            torch.ones((), dtype=torch.float32, device=weight.device),
            w_bf16,
        )

    w_f32 = weight.detach().float()
    cols = orig_shape[-1]
    rows = w_f32.numel() // cols
    w_2d = w_f32.reshape(rows, cols)

    rem = cols % group_size
    if rem != 0:
        pad_cols = group_size - rem
        w_padded = torch.nn.functional.pad(w_2d, (0, pad_cols), value=0.0)
    else:
        w_padded = w_2d
    padded_cols = w_padded.shape[1]
    n_groups = padded_cols // group_size

    global_amax = w_padded.abs().max()
    global_scale = (global_amax / (FP8_E4M3_MAX * NVFP4_MAX)).clamp(min=1e-12).to(torch.float32)

    w_blk = w_padded.reshape(rows, n_groups, group_size)
    blk_amax = w_blk.abs().amax(dim=-1)
    raw_scale = (blk_amax / (NVFP4_MAX * global_scale)).clamp(min=1e-12, max=FP8_E4M3_MAX)
    weight_scale = raw_scale.to(torch.float8_e4m3fn)
    eff_scale = (weight_scale.float() * global_scale).clamp(min=1e-12)

    w_norm = w_blk / eff_scale.unsqueeze(-1)
    pos_tbl = torch.tensor(NVFP4_E2M1_POSITIVE, dtype=torch.float32, device=w_f32.device)
    mag_idx = torch.empty((rows, n_groups, group_size), dtype=torch.uint8, device=w_f32.device)
    chunk_rows = 1024
    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        mag_idx[r0:r1] = torch.argmin(
            (w_norm[r0:r1].abs().unsqueeze(-1) - pos_tbl).abs(), dim=-1
        ).to(torch.uint8)
    sign_bit = (w_norm < 0).to(torch.uint8) << 3
    codes = mag_idx | sign_bit

    flat_codes = codes.reshape(rows, padded_cols)
    weight_packed = ((flat_codes[:, 0::2] & 0x0F) | ((flat_codes[:, 1::2] & 0x0F) << 4)).contiguous()

    dequant_bf16 = dequantize_tensor_nvfp4(
        weight_packed, weight_scale, global_scale, orig_shape
    )
    return weight_packed, weight_scale.contiguous(), global_scale, dequant_bf16


def dequantize_tensor_nvfp4(
    weight_packed: Any,
    weight_scale: Any,
    global_scale: Any,
    orig_shape: tuple[int, ...],
    *,
    group_size: int = NVFP4_GROUP_SIZE,
) -> Any:
    """Reconstruct working bfloat16 weights from packed NVFP4 + micro-block FP8 scales."""
    import torch

    cols = int(orig_shape[-1])
    rows = 1
    for d in orig_shape[:-1]:
        rows *= int(d)

    padded_cols = int(weight_packed.shape[1]) * 2
    n_groups = padded_cols // group_size

    low = (weight_packed & 0x0F).to(torch.long)
    high = ((weight_packed >> 4) & 0x0F).to(torch.long)
    codes = torch.stack((low, high), dim=-1).reshape(rows, n_groups, group_size)

    lut = torch.tensor(NVFP4_E2M1_TABLE, dtype=torch.float32, device=weight_packed.device)
    vals = lut[codes]
    eff_scale = weight_scale.float().to(weight_packed.device) * global_scale.float().to(weight_packed.device)
    deq = (vals * eff_scale.unsqueeze(-1)).reshape(rows, padded_cols)[:, :cols]
    return deq.reshape(orig_shape).to(torch.bfloat16)


def build_nvfp4_quant_config(ignore: list[str]) -> dict[str, Any]:
    """Return compressed-tensors / vLLM Blackwell NVFP4 quantization_config block."""
    return {
        "quant_method": "compressed-tensors",
        "format": "nvfp4-pack-quantized",
        "quantization_status": "compressed",
        "ignore": ignore,
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 4,
                    "type": "float",
                    "symmetric": True,
                    "dynamic": False,
                    "strategy": "tensor_group",
                    "group_size": NVFP4_GROUP_SIZE,
                    "scale_dtype": "float8_e4m3fn",
                },
            }
        },
    }


def quantize_nvfp4_to_dir(
    model_dir: Path,
    out_dir: Path,
    topo: ModelTopology,
    *,
    ignore_list: list[str] | None = None,
) -> dict[str, str]:
    """Stream safetensors layers, quantize eligible weights to NVFP4 (<=4 GiB shards), and write atomically."""
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    extra_ignore = tuple(ignore_list or ())
    ignore = ["lm_head", "re:.*embed_tokens.*", "re:.*norm.*", *extra_ignore]
    copy_model_non_weight_files(model_dir, out_dir)

    writer = ShardedSafetensorsWriter(out_dir, max_shard_bytes=MAX_SHARD_BYTES_4GIB)
    tensor_digests: dict[str, str] = {}

    for _gkey, weights in iter_safetensors_layers(model_dir, topo, cast_fp32_to_bf16=True):
        for name, tensor in weights.items():
            if is_nvfp4_quantizable_tensor(name, extra_ignore):
                dev_t = tensor.to("cuda:0") if torch.cuda.is_available() else tensor
                packed, w_scale, g_scale, _ = quantize_tensor_nvfp4(dev_t)
                stem = name[: -len(".weight")]
                p_name = f"{stem}.weight_packed"
                s_name = f"{stem}.weight_scale"
                g_name = f"{stem}.weight_global_scale"
                sh_name = f"{stem}.weight_shape"
                p_cpu = packed.cpu().contiguous()
                s_cpu = w_scale.cpu().contiguous()
                g_cpu = g_scale.cpu().contiguous()
                sh_cpu = torch.tensor(list(tensor.shape), dtype=torch.int64)
                for k, v in ((p_name, p_cpu), (s_name, s_cpu), (g_name, g_cpu), (sh_name, sh_cpu)):
                    writer.add_tensor(k, v)
                    tensor_digests[k] = tensor_sha256(v)
            else:
                t_cpu = tensor.cpu().contiguous()
                writer.add_tensor(name, t_cpu)
                tensor_digests[name] = tensor_sha256(t_cpu)
        del weights

    writer.finalize()

    cfg_path = out_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["quantization_config"] = build_nvfp4_quant_config(ignore)
        cfg_part = out_dir / ".config.json.part"
        cfg_part.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        os_replace_with_retry(cfg_part, cfg_path)

    return tensor_digests


def compute_nvfp4_digests_in_ram(
    model_dir: Path,
    topo: ModelTopology,
    *,
    ignore_list: list[str] | tuple[str, ...] | None = None,
) -> dict[str, str]:
    """Quantize layer-by-layer in RAM to record exact per-tensor compressed SHA-256 digests."""
    import torch

    extra_ignore = tuple(ignore_list or ())
    digests: dict[str, str] = {}
    for _gkey, weights in iter_safetensors_layers(model_dir, topo, cast_fp32_to_bf16=True):
        for name, tensor in weights.items():
            if is_nvfp4_quantizable_tensor(name, extra_ignore):
                dev_t = tensor.to("cuda:0") if torch.cuda.is_available() else tensor
                packed, w_scale, g_scale, _ = quantize_tensor_nvfp4(dev_t)
                stem = name[: -len(".weight")]
                digests[f"{stem}.weight_packed"] = tensor_sha256(packed.cpu())
                digests[f"{stem}.weight_scale"] = tensor_sha256(w_scale.cpu())
                digests[f"{stem}.weight_global_scale"] = tensor_sha256(g_scale.cpu())
                digests[f"{stem}.weight_shape"] = tensor_sha256(
                    torch.tensor(list(tensor.shape), dtype=torch.int64)
                )
            else:
                digests[name] = tensor_sha256(tensor.cpu())
    return digests


def assert_nvfp4_dir_matches_digests(
    out_dir: Path,
    expected_digests: dict[str, str],
) -> None:
    """Assert persisted NVFP4 safetensors match gated per-tensor compressed SHA-256 digests."""
    actual: dict[str, str] = {}
    for st_path in sorted(out_dir.glob("*.safetensors")):
        with safe_open(str(st_path), framework="pt", device="cpu") as fh:
            for key in sorted(fh.keys()):
                actual[key] = tensor_sha256(fh.get_tensor(key))

    for key, exp_sha in expected_digests.items():
        act_sha = actual.get(key)
        if act_sha != exp_sha:
            raise GateIntegrityError(
                f"NVFP4 digest mismatch on tensor '{key}': {act_sha} != {exp_sha}"
            )
