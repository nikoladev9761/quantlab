"""Deterministic shard-by-shard FP8_DYNAMIC quantizer and DigestVerified emitter."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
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


def fp8_compute_device() -> Any:
    """Return canonical compute device for deterministic FP8 quantization (GPU when available)."""
    import torch

    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def normalize_ignore_patterns(raw: str | Sequence[str] | None) -> tuple[str, ...]:
    """Normalize ignore patterns from str/sequence/None, dropping empty entries."""
    if raw is None:
        return ()
    items: Sequence[str] = (raw,) if isinstance(raw, str) else raw
    cleaned = [pat for pat in (str(x).strip() for x in items) if pat]
    return tuple(dict.fromkeys(cleaned))


def is_fp8_quantizable_tensor(
    name: str, ignore_patterns: str | Sequence[str] | None = None
) -> bool:
    """Return True if tensor should be FP8_DYNAMIC quantized (explicit ignore list applied)."""
    if not name.endswith(".weight"):
        return False
    if is_moe_router_tensor(name) or is_vision_or_projector_tensor(name):
        return False
    if "layers." not in name and ".h." not in name:
        return False
    for pat in (*FP8_IGNORE_SUBSTRINGS, *normalize_ignore_patterns(ignore_patterns)):
        clean = pat.removeprefix("re:.*").removesuffix(".*")
        if clean and clean in name:
            return False
    return True


def quantize_tensor_fp8_dynamic(weight: Any, *, device: Any | None = None) -> tuple[Any, Any, Any]:
    """Deterministically quantize one weight tensor to float8_e4m3fn + per-channel scale.

    Runs on GPU when available (or explicit device) and returns CPU tensors:
    (q_weight_fp8, weight_scale_f32, dequant_bf16).
    """
    import torch

    dev = device if device is not None else fp8_compute_device()
    f8_dtype = torch.float8_e4m3fn
    fp8_max = float(torch.finfo(f8_dtype).max)
    w_f32 = weight.detach().to(device=dev, dtype=torch.float32)
    if w_f32.ndim >= 2:
        amax = w_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    else:
        amax = w_f32.abs().max().clamp(min=1e-12)
    scale = (amax / fp8_max).to(torch.float32)
    q = torch.clamp(w_f32 / scale, -fp8_max, fp8_max).to(f8_dtype)
    dequant = (q.float() * scale).to(torch.bfloat16)
    # compressed-tensors float-quantized (strategy='channel') requires 2D (out_features, 1) weight_scale
    return q.cpu(), scale.cpu(), dequant.cpu()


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
    verify_parity: bool = True,
    sample_activations: np.ndarray | None = None,
) -> dict[str, Any]:
    """Apply optional recipe.transform cleanly to one layer group with < 1e-3 logit parity gate (§3.2)."""
    if transform is None or transform.kind == "none" or not gkey.startswith("layer."):
        return weights
    import torch

    from quantlab_engine.transforms import (
        build_calib_sample_activations,
        get_transform_pass,
        resolve_hadamard_block_size,
        verify_transform_logit_parity,
    )

    xform = get_transform_pass(transform.kind)
    if not xform.is_supported(topo, "fp8"):
        return weights
    layer_idx = int(gkey.split(".", 1)[1])

    # Fold in float32 first so algebraic logit parity (< 1e-3) is checked without bf16 rounding noise
    orig_f32 = {
        k: (v.detach().float().cpu() if torch.is_tensor(v) and v.is_floating_point() else v)
        for k, v in weights.items()
    }
    folded_f32, _ = xform.fold_layer(layer_idx, orig_f32, dict(diag_hessian or {}), transform)

    if verify_parity:
        dim = max(1, int(topo.arch.hidden_size))
        sample_in = (
            sample_activations
            if sample_activations is not None
            else build_calib_sample_activations(None, None, hidden_size=dim, layer_idx=layer_idx)
        )
        rot_bs: int | None = None
        if transform.kind == "hadamard_rotate" and bool(transform.params.get("rotate_residual", True)):
            req_bs = int(transform.params.get("block_size", 64))
            rot_bs = resolve_hadamard_block_size(dim, req_bs)
        verify_transform_logit_parity(
            orig_f32,
            folded_f32,
            sample_in,
            layer_idx=layer_idx,
            norm_kind=topo.arch.norm_kind,
            max_delta=1e-3,
            rotated_input_block_size=rot_bs,
        )

    out: dict[str, Any] = {}
    for k, v in folded_f32.items():
        orig = weights.get(k)
        if torch.is_tensor(v) and torch.is_tensor(orig) and orig.is_floating_point():
            out[k] = v.to(device=orig.device, dtype=orig.dtype)
        else:
            out[k] = v
    return out


def _maybe_transform_endpoints(
    gkey: str,
    weights: dict[str, Any],
    *,
    topo: ModelTopology,
    transform: TransformSpec | None,
    orig_embed_cache: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Rotate embed/tail residual endpoints in streaming order for hadamard_rotate (§3.2)."""
    if (
        transform is None
        or transform.kind != "hadamard_rotate"
        or not bool(transform.params.get("rotate_residual", True))
    ):
        return weights, False

    from quantlab_engine.transforms import (
        fold_residual_endpoints,
        get_transform_pass,
        resolve_endpoint_keys,
    )

    xform = get_transform_pass(transform.kind)
    if not xform.is_supported(topo, "fp8"):
        return weights, False

    block_size = int(transform.params.get("block_size", 64))
    out = dict(weights)

    if gkey == "embed" and out:
        emb_k, _, _ = resolve_endpoint_keys(out)
        emb_k = emb_k or next(iter(out))
        emb_w = out[emb_k]
        if topo.arch.tie_word_embeddings:
            orig_embed_cache["weight"] = emb_w.clone() if hasattr(emb_w, "clone") else emb_w
            orig_embed_cache["embed_key"] = emb_k
        emb_rot, _, _ = fold_residual_endpoints(emb_w, emb_w[:1], None, block_size=block_size)
        out[emb_k] = emb_rot
        return out, False

    if gkey == "tail" and out:
        _, norm_k, lm_k = resolve_endpoint_keys(out)
        lm_w = out.get(lm_k) if lm_k is not None else None
        norm_w = out.get(norm_k) if norm_k is not None else None
        saved_emb_k = str(orig_embed_cache.get("embed_key", ""))
        default_lm_k = (
            "language_model.lm_head.weight"
            if saved_emb_k.startswith("language_model.")
            else "lm_head.weight"
        )
        out_lm_k = lm_k or default_lm_k
        out_norm_k = norm_k or "model.norm.weight"
        untie = lm_w is None and topo.arch.tie_word_embeddings
        if untie:
            orig_emb = orig_embed_cache.pop("weight", None)
            if orig_emb is None:
                return out, False
            _, lm_rot, norm_rot = fold_residual_endpoints(
                orig_emb, None, norm_w, block_size=block_size, untie_from_embed=True
            )
            if lm_rot is not None:
                out[out_lm_k] = lm_rot
            if norm_rot is not None:
                out[out_norm_k] = norm_rot
            return out, True
        if lm_w is not None:
            _, lm_rot, norm_rot = fold_residual_endpoints(
                lm_w[:1], lm_w, norm_w, block_size=block_size, untie_from_embed=False
            )
            if lm_rot is not None:
                out[out_lm_k] = lm_rot
            if norm_rot is not None:
                out[out_norm_k] = norm_rot
        return out, False

    return weights, False


def quantize_fp8_to_dir(
    model_dir: Path,
    out_dir: Path,
    topo: ModelTopology,
    *,
    ignore_list: str | Sequence[str] | None = None,
    ignore_patterns: str | Sequence[str] | None = None,
    use_model_free_ptq: bool = True,
    transform: TransformSpec | None = None,
    diag_hessian: dict[str, Any] | None = None,
    calib_token_ids: Sequence[Sequence[int]] | None = None,
) -> dict[str, str]:
    """Emit FP8_DYNAMIC checkpoint into out_dir (<=4 GiB shards) and return per-tensor SHA-256 map."""
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    base_ignore = [
        "lm_head",
        "re:.*embed_tokens.*",
        "re:.*norm.*",
        "re:.*router.*",
        r"re:.*\.mlp\.gate$",
        "re:.*shared_expert_gate.*",
        "re:.*visual.*",
        "re:.*vision_tower.*",
        "re:.*vision_model.*",
        "re:.*multi_modal_projector.*",
        "re:.*mm_projector.*",
    ]
    effective_ignore = tuple(
        dict.fromkeys(
            (
                *normalize_ignore_patterns(ignore_list),
                *normalize_ignore_patterns(ignore_patterns),
            )
        )
    )
    ignore = list(dict.fromkeys([*base_ignore, *effective_ignore]))
    copied_digests = copy_model_non_weight_files(model_dir, out_dir)

    if use_model_free_ptq and (transform is None or transform.kind == "none"):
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

    # Deterministic GPU-accelerated streaming emission with <= 4 GiB bounded shards and POSIX_FADV_DONTNEED
    from quantlab_engine.transforms import build_calib_sample_activations, resolve_endpoint_keys

    dev = fp8_compute_device()
    writer = ShardedSafetensorsWriter(out_dir, max_shard_bytes=MAX_SHARD_BYTES_4GIB)
    tensor_digests = {}
    orig_embed_cache: dict[str, Any] = {}
    untied_head = False
    calib_sample_acts: np.ndarray | None = None
    for gkey, raw_weights in iter_safetensors_layers(model_dir, topo, cast_fp32_to_bf16=True):
        if gkey == "embed" and calib_token_ids:
            emb_k, _, _ = resolve_endpoint_keys(raw_weights)
            if emb_k is not None:
                calib_sample_acts = build_calib_sample_activations(
                    raw_weights[emb_k],
                    calib_token_ids,
                    hidden_size=max(1, int(topo.arch.hidden_size)),
                )
        if gkey.startswith("layer."):
            weights = _maybe_transform_layer_weights(
                gkey,
                raw_weights,
                topo=topo,
                transform=transform,
                diag_hessian=diag_hessian,
                sample_activations=calib_sample_acts,
            )
        else:
            weights, did_untie = _maybe_transform_endpoints(
                gkey, raw_weights, topo=topo, transform=transform, orig_embed_cache=orig_embed_cache
            )
            untied_head = untied_head or did_untie
        for name, tensor in weights.items():
            if is_fp8_quantizable_tensor(name, ignore_patterns=effective_ignore):
                q, scale, _ = quantize_tensor_fp8_dynamic(tensor, device=dev)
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

    if dev.type == "cuda":
        torch.cuda.empty_cache()

    writer.finalize()

    cfg_path = out_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["quantization_config"] = build_fp8_quant_config(ignore)
        if untied_head:
            cfg["tie_word_embeddings"] = False
        cfg_part = out_dir / ".config.json.part"
        cfg_part.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        os_replace_with_retry(cfg_part, cfg_path)

    _ = copied_digests
    return tensor_digests


def compute_fp8_digests_in_ram(
    model_dir: Path,
    topo: ModelTopology,
    *,
    ignore_patterns: str | Sequence[str] | None = None,
    transform: TransformSpec | None = None,
    diag_hessian: dict[str, Any] | None = None,
    calib_token_ids: Sequence[Sequence[int]] | None = None,
) -> dict[str, str]:
    """Quantize layer-by-layer (GPU-accelerated) to record exact per-tensor digests without disk writes."""
    import torch

    from quantlab_engine.transforms import build_calib_sample_activations, resolve_endpoint_keys

    dev = fp8_compute_device()
    normalized_ignore = normalize_ignore_patterns(ignore_patterns)
    digests: dict[str, str] = {}
    orig_embed_cache: dict[str, Any] = {}
    calib_sample_acts: np.ndarray | None = None
    for gkey, raw_weights in iter_safetensors_layers(model_dir, topo, cast_fp32_to_bf16=True):
        if gkey == "embed" and calib_token_ids:
            emb_k, _, _ = resolve_endpoint_keys(raw_weights)
            if emb_k is not None:
                calib_sample_acts = build_calib_sample_activations(
                    raw_weights[emb_k],
                    calib_token_ids,
                    hidden_size=max(1, int(topo.arch.hidden_size)),
                )
        if gkey.startswith("layer."):
            weights = _maybe_transform_layer_weights(
                gkey,
                raw_weights,
                topo=topo,
                transform=transform,
                diag_hessian=diag_hessian,
                sample_activations=calib_sample_acts,
            )
        else:
            weights, _ = _maybe_transform_endpoints(
                gkey, raw_weights, topo=topo, transform=transform, orig_embed_cache=orig_embed_cache
            )
        for name, tensor in weights.items():
            if is_fp8_quantizable_tensor(name, ignore_patterns=normalized_ignore):
                q, scale, _ = quantize_tensor_fp8_dynamic(tensor, device=dev)
                digests[name] = tensor_sha256(q)
                digests[f"{name[:-len('.weight')]}.weight_scale"] = tensor_sha256(scale)
            else:
                digests[name] = tensor_sha256(tensor.cpu())
        del weights, raw_weights
    if dev.type == "cuda":
        torch.cuda.empty_cache()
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
