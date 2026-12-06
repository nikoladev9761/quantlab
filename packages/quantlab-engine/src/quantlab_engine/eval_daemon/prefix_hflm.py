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

        # Fallback for empty context/continuation or > max_length truncation edge cases
        if fallback_items:
            fb_reqs = [item[1] for item in fallback_items]
            fb_res = super()._loglikelihood_tokens(fb_reqs, disable_tqdm=disable_tqdm, override_bs=override_bs)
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
        #    Batch strictly equal-length stems (up to batch_size) with no padding
        #    and match HFLM's exact softmax_dtype so logits stay numerically aligned.
        bs = max(1, int(override_bs or self.batch_size or 1))
        len_buckets: dict[int, list[tuple[tuple[int, ...], list[tuple[int, int, Any]]]]] = defaultdict(list)
        for stem_key, items in single_token_groups:
            enriched = [(idx, tok_id, requests[idx][0]) for idx, tok_id in items]
            len_buckets[len(stem_key)].append((stem_key, enriched))

        for _, bucket_groups in sorted(len_buckets.items()):
            for start in range(0, len(bucket_groups), bs):
                batch_groups = bucket_groups[start : start + bs]
                input_ids = torch.tensor([list(g[0]) for g in batch_groups], dtype=torch.long, device=self.device)
                out = self.model(input_ids=input_ids, use_cache=False, return_dict=True)
                last_logits = out.logits[:, -1, :]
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
        #    1 forward pass on stem -> immutable KV cache + token-0 logits,
        #    then 1 single forward pass across all K continuations with a 4D block-diagonal causal mask.
        model_dtype = next(self.model.parameters()).dtype
        mask_min = torch.finfo(model_dtype).min

        for stem_key, choices in multi_token_groups:
            stem_len = len(stem_key)
            stem_ids = torch.tensor([list(stem_key)], dtype=torch.long, device=self.device)
            stem_out = self.model(input_ids=stem_ids, use_cache=True, return_dict=True)
            stem_last_lp = F.log_softmax(stem_out.logits[0, -1, :], dim=-1, dtype=self.softmax_dtype)
            stem_greedy = int(stem_last_lp.argmax(dim=-1).item())
            past_kv = stem_out.past_key_values

            total_q = sum(len(c) for _, c in choices)
            concat_ids = torch.empty((1, total_q), dtype=torch.long, device=self.device)
            pos_ids = torch.empty((1, total_q), dtype=torch.long, device=self.device)
            mask_4d = torch.full((1, 1, total_q, stem_len + total_q), mask_min, dtype=model_dtype, device=self.device)

            cursor = 0
            offsets: list[tuple[int, int, list[int], Any]] = []
            for orig_idx, cont_ids in choices:
                lk = len(cont_ids)
                concat_ids[0, cursor : cursor + lk] = torch.tensor(cont_ids, dtype=torch.long, device=self.device)
                pos_ids[0, cursor : cursor + lk] = torch.arange(
                    stem_len, stem_len + lk, dtype=torch.long, device=self.device
                )
                mask_4d[0, 0, cursor : cursor + lk, :stem_len] = 0.0
                tril = torch.tril(torch.ones((lk, lk), dtype=torch.bool, device=self.device))
                block_slice = mask_4d[0, 0, cursor : cursor + lk, stem_len + cursor : stem_len + cursor + lk]
                block_slice.masked_fill_(tril, 0.0)
                offsets.append((orig_idx, cursor, cont_ids, requests[orig_idx][0]))
                cursor += lk

            cont_out = self.model(
                input_ids=concat_ids,
                attention_mask=mask_4d,
                position_ids=pos_ids,
                past_key_values=past_kv,
                use_cache=False,
                return_dict=True,
            )
            cont_lp = F.log_softmax(cont_out.logits[0], dim=-1, dtype=self.softmax_dtype)
            cont_greedy = cont_lp.argmax(dim=-1)

            for orig_idx, offset, cont_ids, req_str in offsets:
                lk = len(cont_ids)
                tok0 = cont_ids[0]
                tok_lps = [stem_last_lp[tok0]]
                greedy = stem_greedy == tok0
                for j in range(1, lk):
                    tok_j = cont_ids[j]
                    row_idx = offset + j - 1
                    tok_lps.append(cont_lp[row_idx, tok_j])
                    if greedy and int(cont_greedy[row_idx].item()) != tok_j:
                        greedy = False
                score = float(torch.stack(tok_lps).sum().item())
                ans = (score, greedy)
                results[orig_idx] = ans
                if req_str is not None:
                    self.cache_hook.add_partial("loglikelihood", req_str, ans)

        assert all(r is not None for r in results)
        return [r for r in results if r is not None]
