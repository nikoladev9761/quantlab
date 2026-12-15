"""Top-128 + exact tail-mass zstd KLD reference encoder and DPI evaluator (§4.2 Mech 3)."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np

MAGIC = b"QLKLD1\x00\x00"
TOP_K = 128


def save_kld_tail_ref(
    out_path: Path,
    logits_batches: list[Any],
    *,
    top_k: int = TOP_K,
) -> Path:
    """Compress baseline lm_head logits into Top-K (token_id, fp16_logprob) + p_tail zstd archive."""
    import torch
    import zstandard as zstd

    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_positions = 0
    k_eff: int | None = None

    encoded_chunks: list[bytes] = []
    for logits in logits_batches:
        # logits: [batch, seq_len, vocab]
        flat = logits.detach().float().reshape(-1, logits.shape[-1])
        log_probs = torch.log_softmax(flat, dim=-1)
        k = min(top_k, int(flat.shape[-1]))
        if k_eff is None:
            k_eff = k
        top_lp, top_idx = torch.topk(log_probs, k=k, dim=-1)
        top_mass = torch.exp(top_lp).sum(dim=-1)
        p_tail = torch.clamp(1.0 - top_mass, min=1e-12)

        n_pos = int(flat.shape[0])
        all_positions += n_pos
        idx_np = top_idx.cpu().numpy().astype(np.int32)
        lp_np = top_lp.cpu().to(torch.float16).view(torch.uint16).numpy().astype(np.uint16)
        tail_np = p_tail.cpu().numpy().astype(np.float32)

        for row in range(n_pos):
            encoded_chunks.append(struct.pack("<f", float(tail_np[row])))
            encoded_chunks.append(idx_np[row].tobytes())
            encoded_chunks.append(lp_np[row].tobytes())

    header = struct.pack("<8sII", MAGIC, all_positions, k_eff or 0)
    raw_bytes = header + b"".join(encoded_chunks)
    cctx = zstd.ZstdCompressor(level=6)
    out_path.write_bytes(cctx.compress(raw_bytes))
    return out_path


def load_kld_tail_ref(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode (indices [N, K], logprobs_f32 [N, K], p_tail_f64 [N]) from zstd archive."""
    import torch
    import zstandard as zstd

    dctx = zstd.ZstdDecompressor()
    raw = dctx.decompress(path.read_bytes())
    magic, n_pos, k = struct.unpack_from("<8sII", raw, 0)
    if magic != MAGIC:
        raise ValueError(f"Invalid KLD reference archive header in {path}")
    off = 16
    indices = np.empty((n_pos, k), dtype=np.int32)
    lp_u16 = np.empty((n_pos, k), dtype=np.uint16)
    p_tail = np.empty((n_pos,), dtype=np.float64)

    idx_bytes = k * 4
    lp_bytes = k * 2
    for row in range(n_pos):
        (p_tail[row],) = struct.unpack_from("<f", raw, off)
        off += 4
        indices[row] = np.frombuffer(raw, dtype=np.int32, count=k, offset=off)
        off += idx_bytes
        lp_u16[row] = np.frombuffer(raw, dtype=np.uint16, count=k, offset=off)
        off += lp_bytes

    lp_f32 = torch.from_numpy(lp_u16.copy()).view(torch.float16).float().numpy()
    return indices, lp_f32, p_tail


def compute_dpi_kld(ref_path: Path, cand_logits_batches: list[Any]) -> float:
    """Compute exact DPI lower-bound KL divergence KL_{TopK+tail}(P || Q)."""
    import torch

    ref_idx, ref_lp, ref_ptail = load_kld_tail_ref(ref_path)
    cand_flat_list = [b.detach().float().reshape(-1, b.shape[-1]) for b in cand_logits_batches]
    if not cand_flat_list:
        return 0.0
    cand_logits = torch.cat(cand_flat_list, dim=0)
    cand_lp_all = torch.log_softmax(cand_logits, dim=-1)

    n_pos = min(ref_idx.shape[0], int(cand_lp_all.shape[0]))
    if n_pos == 0:
        return 0.0

    idx_t = torch.from_numpy(ref_idx[:n_pos]).long()
    p_lp_t = torch.from_numpy(ref_lp[:n_pos]).double()
    p_top = torch.exp(p_lp_t)
    q_lp_t = torch.gather(cand_lp_all[:n_pos], dim=-1, index=idx_t).double()
    q_top = torch.exp(q_lp_t)

    p_tail = torch.from_numpy(ref_ptail[:n_pos]).double().clamp(min=1e-12)
    q_tail = torch.clamp(1.0 - q_top.sum(dim=-1), min=1e-12)

    kl_top = (p_top * (p_lp_t - q_lp_t)).sum(dim=-1)
    kl_tail = p_tail * torch.log(p_tail / q_tail)
    kl = torch.clamp(kl_top + kl_tail, min=0.0)
    return float(kl.mean().item())
