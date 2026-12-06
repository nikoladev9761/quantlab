"""Streaming calibration KLD evaluation helper for cheap pre-gate screening (F-16)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from quantlab_core.ir import ModelTopology
from quantlab_core.ports import QuantCodec, RawCandidateHandle, SharedModelAssets

from quantlab_engine.profiler.kld_tail_ref import compute_dpi_kld


def evaluate_candidate_kld(
    codec: QuantCodec,
    candidate: RawCandidateHandle,
    topo: ModelTopology,
    assets: SharedModelAssets,
) -> float:
    """Evaluate calibration DPI Top-128 + p_tail KLD using codec.stream_reference_weights()."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    if assets.kld_tail_ref_path is None or not Path(assets.kld_tail_ref_path).is_file():
        raise FileNotFoundError("Missing kld_tail_ref_path on SharedModelAssets")
    if not assets.kld_token_ids:
        raise ValueError("SharedModelAssets.kld_token_ids is empty")

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = AutoConfig.from_pretrained(topo.source_path, local_files_only=True)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager")

    for batch in codec.stream_reference_weights(candidate, topo):
        casted: dict[str, Any] = {}
        for k, v in batch.tensors.items():
            if torch.is_tensor(v) and v.is_floating_point():
                casted[k] = v.to(device=dev, dtype=torch.bfloat16)
            elif torch.is_tensor(v):
                casted[k] = v.to(device=dev)
            else:
                casted[k] = v
        model.load_state_dict(casted, strict=False, assign=True)

    for attr in ("model", "language_model"):
        sub = getattr(model, attr, None)
        if sub is not None:
            inner = getattr(sub, "model", sub)
            if hasattr(inner, "rotary_emb"):
                inner.rotary_emb = type(inner.rotary_emb)(config=cfg).to(dev)
    if topo.arch.tie_word_embeddings:
        model.tie_weights()
    model.eval()

    logits_batches: list[Any] = []
    with torch.inference_mode():
        kld_ids = torch.tensor(assets.kld_token_ids, dtype=torch.long, device=dev)
        for i in range(0, int(kld_ids.shape[0]), 4):
            chunk = kld_ids[i : i + 4]
            logits = model(chunk).logits
            logits_batches.append(logits.cpu())

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return compute_dpi_kld(Path(assets.kld_tail_ref_path), logits_batches)
