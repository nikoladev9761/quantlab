"""MoE architecture helpers for Qwen3-30B-A3B, Mixtral, and DeepSeek MoE models (M8)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from typing import Any

from quantlab_core.ir.topology import ModelTopology

_EXPERT_GATE_UP_RE = re.compile(
    r"^(.+\.(?:layers|h|blocks)\.\d+\.(?:mlp|block_sparse_moe)\.(?:experts\.\d+))\.(gate_proj|w1)\.weight$"
)
_SHARED_EXPERT_GATE_RE = re.compile(
    r"^(.+\.(?:layers|h|blocks)\.\d+\.(?:mlp|block_sparse_moe)\.shared_expert)\.gate_proj\.weight$"
)
_PER_EXPERT_WEIGHT_RE = re.compile(
    r"^(.*experts)\.(\d+)\.(gate_proj|up_proj|down_proj|w1|w2|w3)\.weight$"
)


def is_moe_router_tensor(name: str) -> bool:
    """Return True for MoE router / gating tensors that must remain unquantized."""
    low = name.lower()
    if "gate_proj" in low:
        return False
    return (
        "router" in low
        or "shared_expert_gate" in low
        or low.endswith((".mlp.gate.weight", ".block_sparse_moe.gate.weight", ".gate.weight"))
    )


def extract_moe_coupled_groups(topo: ModelTopology) -> list[tuple[str, ...]]:
    """Build atomic coupled MCKP groups for MoE models (QKV + per-expert gate/up)."""
    tensor_names = {t.name for t in topo.tensors}
    groups: list[tuple[str, ...]] = []

    if tensor_names:
        # Infer prefixes for attention & per-expert FFN from actual tensor names
        layer_prefixes: set[str] = set()
        layer_re = re.compile(r"^((?:language_model\.)?model\.layers\.\d+)\.")
        for tname in tensor_names:
            m = layer_re.match(tname)
            if m:
                layer_prefixes.add(m.group(1))
        for p in sorted(layer_prefixes, key=lambda s: int(s.rsplit(".", 1)[-1])):
            qkv = (
                f"{p}.self_attn.q_proj.weight",
                f"{p}.self_attn.k_proj.weight",
                f"{p}.self_attn.v_proj.weight",
            )
            if all(x in tensor_names for x in qkv):
                groups.append(qkv)

        expert_pairs: dict[str, str] = {}
        for tname in sorted(tensor_names):
            m = _EXPERT_GATE_UP_RE.match(tname)
            if m:
                prefix, kind = m.group(1), m.group(2)
                partner = f"{prefix}.up_proj.weight" if kind == "gate_proj" else f"{prefix}.w3.weight"
                if partner in tensor_names:
                    expert_pairs[tname] = partner
                continue
            ms = _SHARED_EXPERT_GATE_RE.match(tname)
            if ms:
                partner = f"{ms.group(1)}.up_proj.weight"
                if partner in tensor_names:
                    expert_pairs[tname] = partner
        for gate_name, up_name in expert_pairs.items():
            groups.append((gate_name, up_name))
        if groups:
            return groups

    # Header-less topology fallback using num_hidden_layers & num_experts
    num_experts = max(1, topo.arch.num_experts)
    for idx in range(topo.arch.num_hidden_layers):
        p = f"model.layers.{idx}"
        groups.append(
            (
                f"{p}.self_attn.q_proj.weight",
                f"{p}.self_attn.k_proj.weight",
                f"{p}.self_attn.v_proj.weight",
            )
        )
        if topo.arch.is_moe and topo.arch.num_experts > 1:
            for e in range(num_experts):
                groups.append(
                    (
                        f"{p}.mlp.experts.{e}.gate_proj.weight",
                        f"{p}.mlp.experts.{e}.up_proj.weight",
                    )
                )
        else:
            groups.append((f"{p}.mlp.gate_proj.weight", f"{p}.mlp.up_proj.weight"))
    return groups


def compute_moe_active_params(
    topo: ModelTopology,
    *,
    num_experts_per_tok: int = 8,
) -> int:
    """Estimate active per-token parameters for an MoE ModelTopology."""
    if not topo.arch.is_moe or topo.arch.num_experts <= 1:
        return int(topo.param_count)

    # Approximate fraction of non-expert + top-k active expert params
    expert_tensors = [t for t in topo.tensors if ".experts." in t.name]
    if expert_tensors:
        expert_elems = 0
        for t in expert_tensors:
            elems = 1
            for d in t.shape:
                elems *= int(d)
            expert_elems += elems
        non_expert = max(0, topo.param_count - expert_elems)
        active_experts = int(expert_elems * min(num_experts_per_tok, topo.arch.num_experts) / topo.arch.num_experts)
        return non_expert + active_experts

    # Fallback when tensor list is empty
    ratio = min(1.0, float(num_experts_per_tok) / float(topo.arch.num_experts))
    # Roughly ~85% of MoE weights live in routed experts for 30B-A3B class models
    return int(topo.param_count * (0.15 + 0.85 * ratio))


def pack_fused_moe_experts_for_state_dict(
    tensors: Mapping[str, Any],
    expected_keys: AbstractSet[str],
) -> dict[str, Any]:
    """Pack per-expert HF safetensors weights into transformers 5.x fused 3D Experts parameters.

    HF MoE checkpoints (e.g. Qwen1.5-MoE-A2.7B-Chat, Qwen3-30B-A3B) store individual 2D matrices
    ``*.experts.{e}.{gate_proj,up_proj,down_proj}.weight`` while transformers 5.x ``Qwen2MoeExperts``
    / ``Qwen3MoeExperts`` expect 3D parameters ``*.experts.gate_up_proj`` ([E, 2*I, H]) and
    ``*.experts.down_proj`` ([E, H, I]).
    """
    if not expected_keys:
        return dict(tensors)

    grouped: dict[str, dict[int, dict[str, tuple[str, Any]]]] = {}
    for k, v in tensors.items():
        m = _PER_EXPERT_WEIGHT_RE.match(k)
        if m is None:
            continue
        base, e_idx, proj = m.group(1), int(m.group(2)), m.group(3)
        if f"{base}.gate_up_proj" in expected_keys or f"{base}.down_proj" in expected_keys:
            grouped.setdefault(base, {}).setdefault(e_idx, {})[proj] = (k, v)

    if not grouped:
        return dict(tensors)

    import torch

    out = dict(tensors)
    for base, experts in grouped.items():
        expert_ids = sorted(experts.keys())
        n_exp = len(expert_ids)
        gu_key = f"{base}.gate_up_proj"
        if gu_key in expected_keys and n_exp > 0:
            first_projs = experts[expert_ids[0]]
            fg = first_projs.get("gate_proj") or first_projs.get("w1")
            fu = first_projs.get("up_proj") or first_projs.get("w3")
            if fg is not None and fu is not None and all(
                (experts[e].get("gate_proj") or experts[e].get("w1")) is not None
                and (experts[e].get("up_proj") or experts[e].get("w3")) is not None
                for e in expert_ids
            ):
                g_rows = int(fg[1].shape[0])
                u_rows = int(fu[1].shape[0])
                cols = int(fg[1].shape[1])
                gu_out = torch.empty(
                    (n_exp, g_rows + u_rows, cols),
                    dtype=fg[1].dtype,
                    device=fg[1].device,
                )
                for idx, e_idx in enumerate(expert_ids):
                    projs = experts[e_idx]
                    g_key, g_t = projs.get("gate_proj") or projs["w1"]
                    u_key, u_t = projs.get("up_proj") or projs["w3"]
                    gu_out[idx, :g_rows].copy_(g_t)
                    gu_out[idx, g_rows:].copy_(u_t)
                    out.pop(g_key, None)
                    out.pop(u_key, None)
                out[gu_key] = gu_out

        dn_key = f"{base}.down_proj"
        if dn_key in expected_keys and n_exp > 0:
            first_projs = experts[expert_ids[0]]
            fd = first_projs.get("down_proj") or first_projs.get("w2")
            if fd is not None and all(
                (experts[e].get("down_proj") or experts[e].get("w2")) is not None
                for e in expert_ids
            ):
                dn_out = torch.empty(
                    (n_exp, *fd[1].shape),
                    dtype=fd[1].dtype,
                    device=fd[1].device,
                )
                for idx, e_idx in enumerate(expert_ids):
                    projs = experts[e_idx]
                    d_key, d_t = projs.get("down_proj") or projs["w2"]
                    dn_out[idx].copy_(d_t)
                    out.pop(d_key, None)
                out[dn_key] = dn_out

    return out
