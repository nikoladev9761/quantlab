"""MoE architecture helpers for Qwen3-30B-A3B, Mixtral, and DeepSeek MoE models (M8)."""

from __future__ import annotations

import re

from quantlab_core.ir.topology import ModelTopology

_EXPERT_GATE_UP_RE = re.compile(
    r"^(.+\.(?:layers|h|blocks)\.\d+\.(?:mlp|block_sparse_moe)\.(?:experts\.\d+))\.(gate_proj|w1)\.weight$"
)
_SHARED_EXPERT_GATE_RE = re.compile(
    r"^(.+\.(?:layers|h|blocks)\.\d+\.(?:mlp|block_sparse_moe)\.shared_expert)\.gate_proj\.weight$"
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
