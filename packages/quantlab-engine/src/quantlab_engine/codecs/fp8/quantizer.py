"""Deterministic shard-by-shard FP8_DYNAMIC quantizer and DigestVerified emitter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from quantlab_core.ir import GateIntegrityError, ModelTopology, TransformSpec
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

FP8_IGNORE_SUBSTRINGS: tuple[str, ...] = (
    "lm_head",
    "embed_tokens",
    "norm",
    "router",
    "gate.weight",
)


def is_fp8_quantizable_tensor(name: str, ignore_patterns: tuple[str, ...] = ()) -> bool:
    """Return True if tensor should be FP8_DYNAMIC quantized (explicit ignore list applied)."""
    if not name.endswith(".weight"):
        return False
    if is_moe_router_tensor(name) or is_vision_or_projector_tensor(name):
        return False
    if "layers." not in name and ".h." not in name:
        return False
    for pat in FP8_IGNORE_SUBSTRINGS + ignore_patterns:
        clean = pat.removeprefix("re:.*").removesuffix(".*")
        if clean and clean in name:
            return False
    return True


def quantize_tensor_fp8_dynamic(weight: Any) -> tuple[Any, Any, Any]:
    """Deterministically quantize one weight tensor to float8_e4m3fn + per-channel scale.

    Returns: (q_weight_fp8, weight_scale_f32, dequant_bf16)
    """
    import torch

    f8_dtype = torch.float8_e4m3fn
    fp8_max = float(torch.finfo(f8_dtype).max)
    w_f32 = weight.detach().float()
    if w_f32.ndim >= 2:
        amax = w_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    else:
        amax = w_f32.abs().max().clamp(min=1e-12)
    scale = (amax / fp8_max).to(torch.float32)
    q = torch.clamp(w_f32 / scale, -fp8_max, fp8_max).to(f8_dtype)
    dequant = (q.float() * scale).to(torch.bfloat16)
    return q, scale.squeeze(-1) if scale.ndim >= 2 and scale.shape[-1] == 1 else scale, dequant


def build_fp8_quant_config(ignore: list[str]) -> dict[str, Any]:
    """Return HF compressed-tensors FP8_DYNAMIC quantization_config block."""
    return {
        "quant_method": "compressed-tensors",
        "format": "float-quantized",
        "quantization_status": "compressed",
        "ignore": ignore,
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "input_activations": {
                    "num_bits": 8,
                    "type": "float",
                    "symmetric": True,
                    "dynamic": True,
                    "strategy": "token",
                },
                "weights": {
                    "num_bits": 8,
                    "type": "float",
                    "symmetric": True,
                    "dynamic": False,
                    "strategy": "channel",
                },
            }
        },
    }


def _maybe_transform_layer_weights(
    gkey: str,
    weights: dict[str, Any],
    *,
    topo: ModelTopology,
    transform: TransformSpec | None,
    diag_hessian: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply optional recipe.transform cleanly to one layer group before quantization (F-11)."""
    if transform is None or not gkey.startswith("layer."):
        return weights
    from quantlab_engine.transforms import get_transform

    xform = get_transform(transform.kind)
    if not xform.is_supported(topo, "fp8"):
        return weights
    layer_idx = int(gkey.split(".", 1)[1])
    folded, _ = xform.fold_layer(layer_idx, weights, dict(diag_hessian or {}), transform)
    return folded


def quantize_fp8_to_dir(
    model_dir: Path,
    out_dir: Path,
    topo: ModelTopology,
    *,
    ignore_list: list[str] | None = None,
    use_model_free_ptq: bool = True,
    transform: TransformSpec | None = None,
    diag_hessian: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Emit FP8_DYNAMIC checkpoint into out_dir (<=4 GiB shards) and return per-tensor SHA-256 map."""
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    ignore = list(ignore_list or ["lm_head", "re:.*embed_tokens.*", "re:.*norm.*"])
    copied_digests = copy_model_non_weight_files(model_dir, out_dir)

    if use_model_free_ptq and transform is None:
        try:
            from llmcompressor import model_free_ptq  # type: ignore[import-not-found]

            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            model_free_ptq(
                model_stub=str(model_dir),
                save_directory=str(out_dir),
                scheme="FP8_DYNAMIC",
                ignore=ignore,
                device=device,
            )
            tensor_digests: dict[str, str] = {}
            for st_path in sorted(out_dir.glob("*.safetensors")):
                with safe_open(str(st_path), framework="pt", device="cpu") as f:
                    for key in sorted(f.keys()):
                        tensor_digests[key] = tensor_sha256(f.get_tensor(key))
            if tensor_digests:
                return tensor_digests
        except (ImportError, OSError, RuntimeError, ValueError, TypeError):
            # Fall back to deterministic shard-by-shard FP8 emission below
            tensor_digests = {}

    # Deterministic streaming emission with <= 4 GiB bounded shards and POSIX_FADV_DONTNEED
    writer = ShardedSafetensorsWriter(out_dir, max_shard_bytes=MAX_SHARD_BYTES_4GIB)
    tensor_digests = {}
    for gkey, raw_weights in iter_safetensors_layers(model_dir, topo, cast_fp32_to_bf16=True):
        weights = _maybe_transform_layer_weights(
            gkey, raw_weights, topo=topo, transform=transform, diag_hessian=diag_hessian
        )
        for name, tensor in weights.items():
            if is_fp8_quantizable_tensor(name):
                q, scale, _ = quantize_tensor_fp8_dynamic(tensor.cpu())
                q_cpu = q.contiguous()
                s_cpu = scale.contiguous()
                scale_name = f"{name[:-len('.weight')]}.weight_scale"
                writer.add_tensor(name, q_cpu)
                writer.add_tensor(scale_name, s_cpu)
                tensor_digests[name] = tensor_sha256(q_cpu)
                tensor_digests[scale_name] = tensor_sha256(s_cpu)
            else:
                t_cpu = tensor.cpu().contiguous()
                writer.add_tensor(name, t_cpu)
                tensor_digests[name] = tensor_sha256(t_cpu)
        del weights, raw_weights

    writer.finalize()

    cfg_path = out_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["quantization_config"] = build_fp8_quant_config(ignore)
        cfg_part = out_dir / ".config.json.part"
        cfg_part.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        os_replace_with_retry(cfg_part, cfg_path)

    _ = copied_digests
    return tensor_digests


def compute_fp8_digests_in_ram(
    model_dir: Path,
    topo: ModelTopology,
    *,
    transform: TransformSpec | None = None,
    diag_hessian: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Quantize layer-by-layer in RAM to record exact per-tensor digests without disk writes."""
    digests: dict[str, str] = {}
    for gkey, raw_weights in iter_safetensors_layers(model_dir, topo, cast_fp32_to_bf16=True):
        weights = _maybe_transform_layer_weights(
            gkey, raw_weights, topo=topo, transform=transform, diag_hessian=diag_hessian
        )
        for name, tensor in weights.items():
            if is_fp8_quantizable_tensor(name):
                q, scale, _ = quantize_tensor_fp8_dynamic(tensor.cpu())
                digests[name] = tensor_sha256(q)
                digests[f"{name[:-len('.weight')]}.weight_scale"] = tensor_sha256(scale)
            else:
                digests[name] = tensor_sha256(tensor.cpu())
    return digests


def assert_fp8_dir_matches_digests(out_dir: Path, expected_digests: dict[str, str]) -> None:
    """Assert every persisted tensor in out_dir matches DigestVerifiedRecipeHandle digests."""
    seen: dict[str, str] = {}
    for st_path in sorted(out_dir.glob("*.safetensors")):
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            for key in list(f.keys()):
                seen[key] = tensor_sha256(f.get_tensor(key))
    for key, exp in expected_digests.items():
        actual = seen.get(key)
        if actual != exp:
            raise GateIntegrityError(
                f"FP8 tensor digest mismatch for '{key}': expected {exp[:16]}, got {str(actual)[:16]}"
            )
