"""hf-ref-v2: Offload-optimal shared-stem prefix KV evaluator (architecture_v2.md §5.2)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch
import torch.nn.functional as F
from lm_eval.models.huggingface import HFLM  # type: ignore[import-not-found]


def enforce_no_tf32() -> None:
    """Enforce deterministic non-TF32 matrix math per architecture_v2.md §5.2."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


class PrefixHFLM(HFLM):
    """hf-ref-v2 evaluator: 1-pass stem logit slicing (MMLU) + 1-pass block-diagonal KV scoring."""

    def __init__(self, *args: Any, attn_implementation: str = "eager", **kwargs: Any) -> None:
        enforce_no_tf32()
        pretrained = args[0] if args else kwargs.get("pretrained")
        if isinstance(pretrained, str):
            kwargs.setdefault("attn_implementation", attn_implementation)
        super().__init__(*args, **kwargs)
        enforce_no_tf32()

    def generate_until(self, requests: list[Any], disable_tqdm: bool = False) -> list[str]:
        """Clamp decode batch size deterministically by max prompt length to avoid eager O(L^2) OOM."""
        enforce_no_tf32()
        if not requests or self.batch_size == "auto":
            return super().generate_until(requests, disable_tqdm=disable_tqdm)
        orig_bs = int(self.batch_size_per_gpu)
        max_ctx = max((len(self.tok_encode(req.args[0])) for req in requests), default=0)
        # Eager attention float32 softmax allocates B * H * L^2 * 4 bytes during prefill
        # (e.g. 5-shot GSM8K L~1400 -> ~220 MiB/item on 7B/8B; cap B to stay safely inside V_use).
        if max_ctx > 1024:
            capped_bs = min(orig_bs, 2)
        elif max_ctx > 512:
            capped_bs = min(orig_bs, 4)
        else:
            capped_bs = min(orig_bs, 8)
        self.batch_size_per_gpu = max(1, capped_bs)
        try:
            return super().generate_until(requests, disable_tqdm=disable_tqdm)
        finally:
            self.batch_size_per_gpu = orig_bs

    def _resolve_text_backbone(self) -> tuple[Any, Any]:
        """Resolve text transformer backbone and lm_head across both CausalLM and Multimodal VLMs."""
        outer = getattr(self.model, "model", None)
        lm_head = getattr(self.model, "lm_head", None)
        if outer is not None and hasattr(outer, "language_model"):
            return outer.language_model, lm_head
        if outer is None and hasattr(self.model, "language_model"):
            lm = self.model.language_model
            return getattr(lm, "model", lm), getattr(lm, "lm_head", lm_head)
        return outer, lm_head

    def _forward_last_token_logits(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        stem_lens: list[int],
        use_cache: bool,
    ) -> tuple[torch.Tensor, Any]:
        """Compute logits ONLY at each sequence's final real stem token (avoids [B, L, V] OOM)."""
        backbone, lm_head = self._resolve_text_backbone()
        cur_b = len(stem_lens)
        if backbone is not None and lm_head is not None and callable(lm_head):
            kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "use_cache": use_cache,
                "return_dict": True,
            }
            if attention_mask is not None:
                kwargs["attention_mask"] = attention_mask
            base_out = backbone(**kwargs)
            hidden = base_out.last_hidden_state
            idx_rows = torch.arange(cur_b, device=hidden.device)
            idx_cols = torch.tensor(
                [sl - 1 for sl in stem_lens], dtype=torch.long, device=hidden.device
            )
            selected_h = hidden[idx_rows, idx_cols, :]
            head_w = getattr(lm_head, "weight", None)
            if head_w is not None and selected_h.device != head_w.device:
                selected_h = selected_h.to(head_w.device)
            last_logits = lm_head(selected_h)
            return last_logits, getattr(base_out, "past_key_values", None)

        kwargs = {"input_ids": input_ids, "use_cache": use_cache, "return_dict": True}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        out = self.model(**kwargs)
        idx_rows = torch.arange(cur_b, device=out.logits.device)
        idx_cols = torch.tensor(
            [sl - 1 for sl in stem_lens], dtype=torch.long, device=out.logits.device
        )
        return out.logits[idx_rows, idx_cols, :], getattr(out, "past_key_values", None)

    @torch.no_grad()
    def _loglikelihood_tokens(
        self,
        requests: list[tuple[tuple[str, str], list[int], list[int]]],
        disable_tqdm: bool = False,
        override_bs: int | None = None,
    ) -> list[tuple[float, bool]]:
        enforce_no_tf32()
        if not requests:
            return []

        results: list[tuple[float, bool] | None] = [None] * len(requests)
        fallback_items: list[tuple[int, tuple[tuple[str, str], list[int], list[int]]]] = []
        stem_groups: dict[tuple[int, ...], list[tuple[int, list[int]]]] = defaultdict(list)

        for idx, req in enumerate(requests):
            _, ctx_enc, cont_enc = req
            if not ctx_enc or not cont_enc:
                fallback_items.append((idx, req))
                continue
            if len(ctx_enc) + len(cont_enc) > self.max_length:
                fallback_items.append((idx, req))
                continue
            stem_groups[tuple(ctx_enc)].append((idx, cont_enc))

        # Fallback for empty context/continuation or > max_length truncation edge cases.
        # Always force override_bs=1 because >max_length stems (e.g. 5-shot MMLU on Llama-2 4096)
        # otherwise allocate O(B * H * L^2) eager attention + [B, L, V] logits and OOM on >=13B.
        if fallback_items:
            fb_reqs = [item[1] for item in fallback_items]
            fb_res = super()._loglikelihood_tokens(fb_reqs, disable_tqdm=disable_tqdm, override_bs=1)
            for (idx, _), res in zip(fallback_items, fb_res):
                results[idx] = res

        # Partition stem groups into single-token continuations vs multi-token continuations
        single_token_groups: list[tuple[tuple[int, ...], list[tuple[int, int]]]] = []
        multi_token_groups: list[tuple[tuple[int, ...], list[tuple[int, list[int]]]]] = []

        for stem_key, items in stem_groups.items():
            if all(len(c) == 1 for _, c in items):
                single_token_groups.append((stem_key, [(idx, c[0]) for idx, c in items]))
            else:
                multi_token_groups.append((stem_key, items))

        # 1. Single-token path (e.g. MMLU): 0 extra forward passes beyond stem.
        #    Sort by stem length and batch up to batch_size with right-padding + attention_mask
        #    (reading logits at each stem's exact last real token index sl - 1) so offloaded PCIe
        #    passes stay tightly packed even on small futility blocks.
        bs = max(1, int(override_bs or self.batch_size or 1))
        pad_id = int(
            getattr(self.tokenizer, "pad_token_id", None)
            if getattr(self.tokenizer, "pad_token_id", None) is not None
            else (getattr(self.tokenizer, "eos_token_id", None) or 0)
        )
        sorted_single = sorted(
            (
                (stem_key, [(idx, tok_id, requests[idx][0]) for idx, tok_id in items])
                for stem_key, items in single_token_groups
            ),
            key=lambda g: len(g[0]),
        )

        n_heads = int(getattr(getattr(self.model, "config", None), "num_attention_heads", 32) or 32)
        idx = 0
        n_single = len(sorted_single)
        while idx < n_single:
            # Deterministic length- & head-aware cap avoids eager-attention O(B*H*L^2) spikes
            peek_len = len(sorted_single[min(n_single - 1, idx + bs - 1)][0])
            if peek_len > 1536 and n_heads >= 32:
                eff_bs = 1
            elif peek_len > 1280:
                eff_bs = min(bs, 2)
            elif peek_len > 768:
                eff_bs = min(bs, 4)
            elif peek_len > 512 and n_heads >= 40:
                eff_bs = min(bs, 8)
            else:
                eff_bs = bs
            batch_groups = sorted_single[idx : idx + eff_bs]
            idx += len(batch_groups)
            cur_b = len(batch_groups)
            stem_lens = [len(g[0]) for g in batch_groups]
            max_sl = max(stem_lens)
            if all(sl == max_sl for sl in stem_lens):
                input_ids = torch.tensor(
                    [list(g[0]) for g in batch_groups], dtype=torch.long, device=self.device
                )
                attn_mask = None
            else:
                input_ids = torch.full((cur_b, max_sl), pad_id, dtype=torch.long, device=self.device)
                attn_mask = torch.zeros((cur_b, max_sl), dtype=torch.long, device=self.device)
                for b, (sk, _) in enumerate(batch_groups):
                    sl = stem_lens[b]
                    input_ids[b, :sl] = torch.tensor(list(sk), dtype=torch.long, device=self.device)
                    attn_mask[b, :sl] = 1

            last_logits, _ = self._forward_last_token_logits(
                input_ids=input_ids,
                attention_mask=attn_mask,
                stem_lens=stem_lens,
                use_cache=False,
            )

            last_logprobs = F.log_softmax(last_logits, dim=-1, dtype=self.softmax_dtype)
            greedy_toks = last_logprobs.argmax(dim=-1)

            for b, (_, choices) in enumerate(batch_groups):
                g_tok = int(greedy_toks[b].item())
                lp_row = last_logprobs[b]
                for orig_idx, tok_id, req_str in choices:
                    ans = (float(lp_row[tok_id].item()), g_tok == tok_id)
                    results[orig_idx] = ans
                    if req_str is not None:
                        self.cache_hook.add_partial("loglikelihood", req_str, ans)

        # 2. Multi-token path (e.g. ARC-Challenge, HellaSwag):
        #    Batch stems (up to bs) sorted by length so offloaded PCIe layer transfers amortize
        #    across B stems: 1 batched stem pass -> immutable KV cache, then 1 batched 4D
        #    block-diagonal continuation pass with explicit per-choice position_ids (§5.2).
        model_dtype = next(self.model.parameters()).dtype
        mask_min = torch.finfo(model_dtype).min

        # Sort by (stem_len, total_q) so each batch has minimal padding waste
        sorted_multi = sorted(
            multi_token_groups,
            key=lambda g: (len(g[0]), sum(len(c) for _, c in g[1])),
        )
        # Keep multi-token batch memory bounded (max_q ~ 4*48=192 tokens)
        multi_bs = max(1, min(bs, 16))

        m_idx = 0
        n_multi = len(sorted_multi)
        while m_idx < n_multi:
            peek_stem = len(sorted_multi[min(n_multi - 1, m_idx + multi_bs - 1)][0])
            eff_mbs = multi_bs if peek_stem <= 512 else min(multi_bs, 4)
            batch_items = sorted_multi[m_idx : m_idx + eff_mbs]
            m_idx += len(batch_items)
            cur_b = len(batch_items)
            stem_lens = [len(sk) for sk, _ in batch_items]
            max_stem = max(stem_lens)
            total_qs = [sum(len(c) for _, c in ch) for _, ch in batch_items]
            max_q = max(total_qs)

            stem_ids = torch.full((cur_b, max_stem), pad_id, dtype=torch.long, device=self.device)
            stem_attn = torch.zeros((cur_b, max_stem), dtype=torch.long, device=self.device)
            for b, (stem_key, _) in enumerate(batch_items):
                sl = stem_lens[b]
                stem_ids[b, :sl] = torch.tensor(list(stem_key), dtype=torch.long, device=self.device)
                stem_attn[b, :sl] = 1

            stem_last_logits, past_kv = self._forward_last_token_logits(
                input_ids=stem_ids,
                attention_mask=stem_attn,
                stem_lens=stem_lens,
                use_cache=True,
            )
            stem_last_lp_mat = F.log_softmax(stem_last_logits, dim=-1, dtype=self.softmax_dtype)
            stem_last_lps = [stem_last_lp_mat[b] for b in range(cur_b)]
            stem_greedies = [int(x) for x in stem_last_lp_mat.argmax(dim=-1).tolist()]

            concat_ids = torch.full((cur_b, max_q), pad_id, dtype=torch.long, device=self.device)
            pos_ids = torch.zeros((cur_b, max_q), dtype=torch.long, device=self.device)
            mask_4d = torch.full(
                (cur_b, 1, max_q, max_stem + max_q),
                mask_min,
                dtype=model_dtype,
                device=self.device,
            )

            batch_offsets: list[list[tuple[int, int, list[int], Any]]] = []
            for b, (_, choices) in enumerate(batch_items):
                sl = stem_lens[b]
                cursor = 0
                offsets: list[tuple[int, int, list[int], Any]] = []
                for orig_idx, cont_ids in choices:
                    lk = len(cont_ids)
                    concat_ids[b, cursor : cursor + lk] = torch.tensor(
                        cont_ids, dtype=torch.long, device=self.device
                    )
                    pos_ids[b, cursor : cursor + lk] = torch.arange(
                        sl, sl + lk, dtype=torch.long, device=self.device
                    )
                    mask_4d[b, 0, cursor : cursor + lk, :sl] = 0.0
                    tril = torch.tril(torch.ones((lk, lk), dtype=torch.bool, device=self.device))
                    block_slice = mask_4d[
                        b, 0, cursor : cursor + lk, max_stem + cursor : max_stem + cursor + lk
                    ]
                    block_slice.masked_fill_(tril, 0.0)
                    offsets.append((orig_idx, cursor, cont_ids, requests[orig_idx][0]))
                    cursor += lk
                if cursor < max_q:
                    # Keep padded continuation query rows finite (attend to token 0)
                    mask_4d[b, 0, cursor:max_q, 0] = 0.0
                batch_offsets.append(offsets)

            backbone, lm_head = self._resolve_text_backbone()
            if backbone is not None and lm_head is not None and callable(lm_head):
                cont_hidden = backbone(
                    input_ids=concat_ids,
                    attention_mask=mask_4d,
                    position_ids=pos_ids,
                    past_key_values=past_kv,
                    use_cache=False,
                    return_dict=True,
                ).last_hidden_state
                del past_kv
                head_w = getattr(lm_head, "weight", None)
                for b, offsets in enumerate(batch_offsets):
                    valid_q = total_qs[b]
                    slice_h = cont_hidden[b, :valid_q, :]
                    if head_w is not None and slice_h.device != head_w.device:
                        slice_h = slice_h.to(head_w.device)
                    c_logits_b = lm_head(slice_h)
                    c_lp = F.log_softmax(c_logits_b, dim=-1, dtype=self.softmax_dtype)
                    c_greedy = c_lp.argmax(dim=-1)
                    s_lp = stem_last_lps[b]
                    s_greedy = stem_greedies[b]
                    for orig_idx, offset, cont_ids, req_str in offsets:
                        lk = len(cont_ids)
                        tok0 = cont_ids[0]
                        tok_lps = [s_lp[tok0]]
                        greedy = s_greedy == tok0
                        for j in range(1, lk):
                            tok_j = cont_ids[j]
                            row_idx = offset + j - 1
                            tok_lps.append(c_lp[row_idx, tok_j])
                            if greedy and int(c_greedy[row_idx].item()) != tok_j:
                                greedy = False
                        score = float(torch.stack(tok_lps).sum().item())
                        ans = (score, greedy)
                        results[orig_idx] = ans
                        if req_str is not None:
                            self.cache_hook.add_partial("loglikelihood", req_str, ans)
                    del c_logits_b, c_lp, c_greedy
                del cont_hidden
            else:
                cont_out = self.model(
                    input_ids=concat_ids,
                    attention_mask=mask_4d,
                    position_ids=pos_ids,
                    past_key_values=past_kv,
                    use_cache=False,
                    return_dict=True,
                )
                del past_kv
                for b, offsets in enumerate(batch_offsets):
                    valid_q = total_qs[b]
                    c_lp = F.log_softmax(
                        cont_out.logits[b, :valid_q, :], dim=-1, dtype=self.softmax_dtype
                    )
                    c_greedy = c_lp.argmax(dim=-1)
                    s_lp = stem_last_lps[b]
                    s_greedy = stem_greedies[b]
                    for orig_idx, offset, cont_ids, req_str in offsets:
                        lk = len(cont_ids)
                        tok0 = cont_ids[0]
                        tok_lps = [s_lp[tok0]]
                        greedy = s_greedy == tok0
                        for j in range(1, lk):
                            tok_j = cont_ids[j]
                            row_idx = offset + j - 1
                            tok_lps.append(c_lp[row_idx, tok_j])
                            if greedy and int(c_greedy[row_idx].item()) != tok_j:
                                greedy = False
                        score = float(torch.stack(tok_lps).sum().item())
                        ans = (score, greedy)
                        results[orig_idx] = ans
                        if req_str is not None:
                            self.cache_hook.add_partial("loglikelihood", req_str, ans)
                    del c_lp, c_greedy
                del cont_out

        assert all(r is not None for r in results)
        return [r for r in results if r is not None]
