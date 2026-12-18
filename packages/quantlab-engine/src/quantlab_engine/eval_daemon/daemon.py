"""PersistentEvalDaemon implementing clean 'meta' hydration, hook audit & hf-ref-v2 (§5.2)."""

from __future__ import annotations

import ctypes
import gc
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from quantlab_core.gate_kernel import partition_task_outcomes
from quantlab_core.ir import (
    ExamItemRecord,
    GateIntegrityError,
    HardwareProfile,
    ModelTopology,
    PerItemOutcome,
)
from quantlab_core.ports import EvalPort, QuantCodec, RawCandidateHandle

from quantlab_engine.codecs.base_helpers import (
    enforce_stage_vram_cap,
    iter_safetensors_layers,
    set_oom_score_adj,
)
from quantlab_engine.eval_daemon.item_distiller import distill_lm_eval_samples
from quantlab_engine.eval_daemon.offload_planner import plan_eval_offload
from quantlab_engine.eval_daemon.prefix_hflm import PrefixHFLM, enforce_no_tf32
from quantlab_engine.eval_daemon.shm_dataset import SingleTaskShmStage

_UNSAFE_CODE_TASKS: frozenset[str] = frozenset({"mbpp", "humaneval", "mbpp_plus", "humaneval_plus"})


def assert_clean_module_hooks(model: object) -> None:
    """Assert zero residual forward/pre-forward hooks exist on hydrated model (§5.2)."""
    for name, mod in model.named_modules():  # type: ignore[attr-defined]
        fwd_hooks = getattr(mod, "_forward_hooks", {})
        pre_hooks = getattr(mod, "_forward_pre_hooks", {})
        if fwd_hooks or pre_hooks:
            raise GateIntegrityError(
                f"Residual module hook detected on '{name}' "
                f"(fwd={len(fwd_hooks)}, pre={len(pre_hooks)})"
            )


def _find_decoder_layers(model: object) -> list[Any]:
    for path in (
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("transformer", "h"),
        ("layers",),
    ):
        cur: Any = model
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if cur is not None and hasattr(cur, "__len__"):
            return list(cur)
    return []


def _move_tensors_to_device(obj: Any, dev: Any, *, pin: bool = False) -> Any:
    import torch

    if torch.is_tensor(obj):
        if dev.type == "cpu" and pin and obj.device.type != "cpu":
            return obj.to("cpu", non_blocking=False).pin_memory()
        if dev.type == "cpu" and pin and not obj.is_pinned():
            return obj.pin_memory()
        return obj.to(dev, non_blocking=(dev.type == "cuda"))
    if isinstance(obj, tuple):
        return tuple(_move_tensors_to_device(x, dev, pin=pin) for x in obj)
    if isinstance(obj, list):
        return [_move_tensors_to_device(x, dev, pin=pin) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_tensors_to_device(v, dev, pin=pin) for k, v in obj.items()}
    return obj


_MAX_PINNED_OFFLOAD_BYTES = 8 * (1024**3)


def _release_host_and_cuda_memory() -> None:
    """Reclaim Python objects, CUDA CachingHostAllocator pinned pages, VRAM cache, and glibc arenas."""
    import torch

    gc.collect()
    if hasattr(torch, "_C") and hasattr(torch._C, "_host_emptyCache"):
        try:
            torch._C._host_emptyCache()
        except RuntimeError:
            pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass


def _release_hydrated_model(model: object | None) -> None:
    """Detach offload hooks, clear pinned backing dicts, and return host + CUDA memory to OS."""
    if model is not None:
        cleanup = getattr(model, "_quantlab_offload_cleanup", None)
        if callable(cleanup):
            cleanup()
    _release_host_and_cuda_memory()


def _attach_cpu_offload_hooks(
    model: object,
    layer_device_map: dict[int, str],
    target_dev: Any,
) -> list[Any]:
    """Attach transient CPU <-> CUDA layer offload hooks AFTER clean-hook check (F-02)."""
    import torch

    if target_dev.type != "cuda" or not layer_device_map:
        return []
    cpu_indices = {idx for idx, d in layer_device_map.items() if d == "cpu"}
    if not cpu_indices:
        return []

    layers = _find_decoder_layers(model)
    cpu_dev = torch.device("cpu")
    pin_ok = torch.cuda.is_available()
    pinned_bytes = 0
    handles: list[Any] = []
    backing_dicts: list[dict[str, Any]] = []

    def _to_cpu_backing(t: Any) -> Any:
        nonlocal pin_ok, pinned_bytes
        cpu_t = t.detach().to(cpu_dev)
        nbytes = int(cpu_t.numel() * cpu_t.element_size())
        if pin_ok and not cpu_t.is_pinned() and (pinned_bytes + nbytes) <= _MAX_PINNED_OFFLOAD_BYTES:
            try:
                cpu_t = cpu_t.pin_memory()
                pinned_bytes += nbytes
            except RuntimeError:
                pin_ok = False
        return cpu_t

    for idx in sorted(cpu_indices):
        if idx < 0 or idx >= len(layers):
            continue
        layer_mod = layers[idx]
        cpu_params: dict[str, Any] = {}
        cpu_buffers: dict[str, Any] = {}
        backing_dicts.append(cpu_params)
        backing_dicts.append(cpu_buffers)
        for pname, p in layer_mod.named_parameters():
            cpu_t = _to_cpu_backing(p.data)
            p.data = cpu_t
            cpu_params[pname] = cpu_t
        for bname, b in layer_mod.named_buffers():
            cpu_b = _to_cpu_backing(b.data)
            b.data = cpu_b
            cpu_buffers[bname] = cpu_b

        def _pre_hook(
            mod: Any,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            _cpu_p: dict[str, Any] = cpu_params,
            _cpu_b: dict[str, Any] = cpu_buffers,
        ):
            for pname, p in mod.named_parameters():
                src = _cpu_p[pname]
                p.data = src.to(target_dev, non_blocking=src.is_pinned())
            for bname, b in mod.named_buffers():
                src = _cpu_b[bname]
                b.data = src.to(target_dev, non_blocking=src.is_pinned())
            return _move_tensors_to_device(args, target_dev), _move_tensors_to_device(kwargs, target_dev)

        def _post_hook(
            mod: Any,
            _args: tuple[Any, ...],
            _kwargs: dict[str, Any],
            output: Any,
            _cpu_p: dict[str, Any] = cpu_params,
            _cpu_b: dict[str, Any] = cpu_buffers,
        ):
            for pname, p in mod.named_parameters():
                p.data = _cpu_p[pname]
            for bname, b in mod.named_buffers():
                b.data = _cpu_b[bname]
            return output

        handles.append(layer_mod.register_forward_pre_hook(_pre_hook, with_kwargs=True))
        handles.append(layer_mod.register_forward_hook(_post_hook, with_kwargs=True))

    def _cleanup_offload() -> None:
        for h in handles:
            h.remove()
        handles.clear()
        for d in backing_dicts:
            d.clear()
        backing_dicts.clear()

    model._quantlab_offload_cleanup = _cleanup_offload  # type: ignore[attr-defined]
    return handles


def _apply_layer_weights_into_meta_model(
    model: object,
    tensors: dict[str, object],
    *,
    target_device: object,
    target_dtype: object,
    layer_device_map: dict[int, str] | None = None,
) -> None:
    import re

    import torch

    layer_re = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.")
    casted: dict[str, object] = {}
    for k, v in tensors.items():
        dev = target_device
        if layer_device_map is not None:
            m = layer_re.search(k)
            if m is not None and int(m.group(1)) in layer_device_map:
                dev = torch.device(layer_device_map[int(m.group(1))])
        if torch.is_tensor(v) and v.is_floating_point():
            casted[k] = v.to(device=dev, dtype=target_dtype)
        elif torch.is_tensor(v):
            casted[k] = v.to(device=dev)
        else:
            casted[k] = v
    model.load_state_dict(casted, strict=False, assign=True)  # type: ignore[attr-defined]


def _hydrate_clean_model(
    model_dir: Path,
    topo: ModelTopology,
    *,
    device: str,
    dtype_str: str,
    weight_batches: object,
    layer_device_map: dict[int, str] | None = None,
) -> object:
    """Instantiate fresh skeleton on 'meta' and stream weights layer-by-layer (zero hook bleed)."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    target_dtype = torch.float32 if dtype_str == "float32" else torch.bfloat16
    target_dev = torch.device(device if torch.cuda.is_available() else "cpu")

    cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager")

    for batch in weight_batches:
        tensors = batch.tensors if hasattr(batch, "tensors") else batch[1]
        _apply_layer_weights_into_meta_model(
            model,
            tensors,
            target_device=target_dev,
            target_dtype=target_dtype,
            layer_device_map=layer_device_map,
        )

    # Ensure rotary buffers and any unmaterialized non-persistent buffers live cleanly on target_dev
    for attr_name in ("model", "language_model"):
        sub = getattr(model, attr_name, None)
        if sub is None:
            continue
        inner = getattr(sub, "model", sub)
        if hasattr(inner, "rotary_emb"):
            rotary_cls = type(inner.rotary_emb)
            inner.rotary_emb = rotary_cls(config=cfg).to(target_dev)

    if topo.arch.tie_word_embeddings:
        lm_head = getattr(model, "lm_head", None)
        lm_w = getattr(lm_head, "weight", None)
        if lm_w is None or getattr(lm_w, "is_meta", False):
            model.tie_weights()

    # Final safety pass: ensure zero residual meta tensors (e.g. tied lm_head if omitted)
    for pname, param in model.named_parameters():
        if param.is_meta:
            raise GateIntegrityError(f"Parameter '{pname}' remained on meta device after streaming")

    model.eval()
    assert_clean_module_hooks(model)
    if layer_device_map:
        _attach_cpu_offload_hooks(model, layer_device_map, target_dev)
    return model


class PersistentEvalDaemon(EvalPort):
    """Unified hf-ref-v2 evaluator with single-task /dev/shm staging and meta hydration."""

    def __init__(
        self,
        hardware: HardwareProfile,
        *,
        batch_size: int = 16,
        force_dtype: str | None = None,
        extra_cpu_offload_fraction: float = 0.0,
        allow_unsafe_code_in_sandbox: bool | None = None,
    ) -> None:
        self.hardware = hardware
        self.batch_size = batch_size
        self.force_dtype = force_dtype
        self.extra_cpu_offload_fraction = float(extra_cpu_offload_fraction)
        self.allow_unsafe_code_in_sandbox = allow_unsafe_code_in_sandbox
        self.shm_stage = SingleTaskShmStage()
        set_oom_score_adj(1000)
        enforce_stage_vram_cap(hardware)
        enforce_no_tf32()

    def _can_run_unsafe_code(self, task_name: str) -> bool:
        if task_name not in _UNSAFE_CODE_TASKS:
            return False
        if self.allow_unsafe_code_in_sandbox is not None:
            return bool(self.allow_unsafe_code_in_sandbox)
        return Path("/.dockerenv").exists() or os.environ.get("QUANTLAB_SANDBOXED") == "1"

    def _run_lm_eval_on_model(
        self,
        model: object,
        model_dir: Path,
        tasks: Sequence[str],
        *,
        limit: int | None = None,
        samples_by_task: Mapping[str, Sequence[int]] | None = None,
        batch_size: int | None = None,
        target_device: str | None = None,
    ) -> dict[str, list[PerItemOutcome]]:
        import lm_eval  # type: ignore[import-not-found]
        import torch
        from transformers import AutoTokenizer

        enforce_no_tf32()
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        resolved_dev = target_device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        hflm = PrefixHFLM(
            pretrained=model,
            tokenizer=tokenizer,
            batch_size=batch_size or self.batch_size,
            device=resolved_dev,
        )

        # Single-task /dev/shm staging: run one task group cleanly at a time
        merged: dict[str, list[PerItemOutcome]] = {}
        try:
            for task_name in tasks:
                eval_tasks: list[str] = [task_name]
                task_samples: dict[str, list[int]] | None = None
                if samples_by_task is not None:
                    task_samples = {}
                    if task_name in samples_by_task:
                        ids = sorted({int(x) for x in samples_by_task[task_name]})
                        if ids:
                            task_samples[task_name] = ids
                    else:
                        # Grouped task (e.g. "mmlu"): select only non-empty leaf subtasks
                        prefix = f"{task_name}_"
                        for sub_k, sub_ids in sorted(samples_by_task.items()):
                            if sub_k.startswith(prefix) and sub_ids:
                                ids = sorted({int(x) for x in sub_ids})
                                if ids:
                                    task_samples[sub_k] = ids
                    if not task_samples:
                        continue
                    eval_tasks = list(task_samples.keys())

                self.shm_stage.activate_task(task_name)
                allow_unsafe = any(self._can_run_unsafe_code(et) for et in eval_tasks)
                eval_kwargs: dict[str, Any] = {
                    "model": hflm,
                    "tasks": eval_tasks,
                    "log_samples": True,
                    "confirm_run_unsafe_code": allow_unsafe,
                }
                if task_samples is not None:
                    # lm_eval forbids setting both limit and samples; pass strictly sorted doc_ids
                    eval_kwargs["samples"] = task_samples
                elif limit is not None:
                    eval_kwargs["limit"] = limit
                prev_code_eval = os.environ.get("HF_ALLOW_CODE_EVAL")
                if allow_unsafe:
                    os.environ["HF_ALLOW_CODE_EVAL"] = "1"
                try:
                    res = lm_eval.simple_evaluate(**eval_kwargs)
                finally:
                    if allow_unsafe:
                        if prev_code_eval is None:
                            os.environ.pop("HF_ALLOW_CODE_EVAL", None)
                        else:
                            os.environ["HF_ALLOW_CODE_EVAL"] = prev_code_eval
                part = distill_lm_eval_samples(res, requested_tasks=[task_name])
                del res
                for k, v in part.items():
                    merged.setdefault(k, []).extend(v)
                gc.collect()
        finally:
            self.shm_stage.evict_all()
            del hflm
        return merged

    def evaluate_baseline(
        self,
        model_source: str,
        topo: ModelTopology,
        tasks: Sequence[str],
        *,
        limit: int | None = None,
        doc_ids_by_task: dict[str, set[int]] | None = None,
    ) -> dict[str, list[PerItemOutcome]]:
        import torch

        model_dir = Path(model_source)
        plan = plan_eval_offload(
            topo,
            self.hardware,
            force_dtype=self.force_dtype,
            extra_cpu_offload_fraction=self.extra_cpu_offload_fraction,
        )
        weight_stream = iter_safetensors_layers(model_dir, topo, cast_fp32_to_bf16=True)
        model = _hydrate_clean_model(
            model_dir,
            topo,
            device=plan.device,
            dtype_str=plan.eval_dtype,
            weight_batches=weight_stream,
            layer_device_map=plan.layer_device_map,
        )
        try:
            out = self._run_lm_eval_on_model(
                model,
                model_dir,
                tasks,
                limit=limit,
                target_device=plan.device if torch.cuda.is_available() else "cpu",
            )
            if doc_ids_by_task:
                for tname, allowed_ids in doc_ids_by_task.items():
                    if tname in out:
                        out[tname] = [it for it in out[tname] if it.doc_id in allowed_ids]
            return out
        finally:
            m_ref = model
            del model
            _release_hydrated_model(m_ref)
            del m_ref
            _release_host_and_cuda_memory()

    def evaluate_candidate(
        self,
        codec: QuantCodec,
        candidate: RawCandidateHandle,
        topo: ModelTopology,
        tasks: Sequence[str],
        baseline_by_task: dict[str, list[PerItemOutcome]],
        *,
        futility_callback: Callable[[int, str, dict[str, list[PerItemOutcome]]], bool] | None = None,
        limit: int | None = None,
        doc_ids_by_task: dict[str, set[int]] | None = None,
    ) -> tuple[dict[str, list[PerItemOutcome]], str | None]:
        import torch

        model_dir = Path(topo.source_path)
        plan = plan_eval_offload(
            topo,
            self.hardware,
            force_dtype=self.force_dtype,
            extra_cpu_offload_fraction=self.extra_cpu_offload_fraction,
        )
        weight_stream = codec.stream_reference_weights(candidate, topo)
        model = _hydrate_clean_model(
            model_dir,
            topo,
            device=plan.device,
            dtype_str=plan.eval_dtype,
            weight_batches=weight_stream,
            layer_device_map=plan.layer_device_map,
        )
        eff_dev = plan.device if torch.cuda.is_available() else "cpu"
        aborted_after: str | None = None
        collected: dict[str, list[PerItemOutcome]] = {}
        try:
            # Cumulative stratified round-robin blocks (15%/35%/65%/100%) when baseline items cover full split
            use_cumulative_blocks = (
                futility_callback is not None
                and limit is None
                and bool(tasks)
                and all(len(baseline_by_task.get(t, ())) >= 20 for t in tasks)
            )
            if use_cumulative_blocks:
                assert futility_callback is not None
                # Partition each task into 4 strictly disjoint incremental doc_id blocks
                # (15% -> +20% -> +30% -> +35% = 100% max) keyed by leaf lm_eval task name
                # so passing candidates run 1x total and Block-1 futile rungs abort at 15%.
                block_samples: list[dict[str, dict[str, list[int]]]] = [{}, {}, {}, {}]
                block_keys: list[dict[str, set[tuple[str, int]]]] = [{}, {}, {}, {}]
                for t in tasks:
                    b_list = baseline_by_task[t]
                    part = partition_task_outcomes(b_list, task_id=t)
                    for b_idx in range(4):
                        indices = list(part.scoring_indices_by_block[b_idx])
                        if b_idx == 3:
                            indices.extend(part.qual_indices)
                        subtask_ids: dict[str, set[int]] = {}
                        allowed_keys: set[tuple[str, int]] = set()
                        for idx in indices:
                            item = b_list[idx]
                            if (
                                doc_ids_by_task
                                and t in doc_ids_by_task
                                and item.doc_id not in doc_ids_by_task[t]
                            ):
                                continue
                            leaf_task = (
                                item.stratum
                                if (item.stratum and item.stratum != "default")
                                else t
                            )
                            subtask_ids.setdefault(leaf_task, set()).add(int(item.doc_id))
                            allowed_keys.add((item.stratum, int(item.doc_id)))
                        block_samples[b_idx][t] = {
                            lt: sorted(ids) for lt, ids in sorted(subtask_ids.items()) if ids
                        }
                        block_keys[b_idx][t] = allowed_keys

                for b_idx in range(4):
                    for task_name in tasks:
                        task_samples = block_samples[b_idx].get(task_name)
                        if not task_samples:
                            continue
                        part_out = self._run_lm_eval_on_model(
                            model,
                            model_dir,
                            [task_name],
                            limit=None,
                            samples_by_task=task_samples,
                            target_device=eff_dev,
                        )
                        allowed_keys = block_keys[b_idx][task_name]
                        for k, v in part_out.items():
                            filtered = [
                                it for it in v if (it.stratum, int(it.doc_id)) in allowed_keys
                            ]
                            existing_ids = {
                                (it.stratum, int(it.doc_id), it.prompt_sha256_64)
                                for it in collected.get(k, ())
                            }
                            fresh = [
                                it
                                for it in filtered
                                if (it.stratum, int(it.doc_id), it.prompt_sha256_64)
                                not in existing_ids
                            ]
                            collected.setdefault(k, []).extend(fresh)
                    if b_idx < 3 and futility_callback(b_idx, f"block_{b_idx}", collected):
                        aborted_after = f"block_{b_idx}"
                        break
            else:
                # Evaluate sequentially task-by-task using identical SingleTaskShmStage
                for t_idx, task_name in enumerate(tasks):
                    part_out = self._run_lm_eval_on_model(
                        model, model_dir, [task_name], limit=limit, target_device=eff_dev
                    )
                    for k, v in part_out.items():
                        if doc_ids_by_task and k in doc_ids_by_task:
                            v = [it for it in v if it.doc_id in doc_ids_by_task[k]]
                        collected.setdefault(k, []).extend(v)

                    if futility_callback is not None:
                        should_abort = futility_callback(t_idx, task_name, collected)
                        if should_abort:
                            aborted_after = task_name
                            break
            for items in collected.values():
                items.sort(key=lambda it: (it.stratum, it.doc_id, it.prompt_sha256_64))
            return collected, aborted_after
        finally:
            self.shm_stage.evict_all()
            m_ref = model
            del model
            _release_hydrated_model(m_ref)
            del m_ref
            _release_host_and_cuda_memory()

    def evaluate_artifact_dir(
        self,
        model_dir: Path,
        artifact_dir: Path,
        codec: QuantCodec,
        topo: ModelTopology,
        tasks: Sequence[str],
        *,
        limit: int | None = None,
        doc_ids_by_task: dict[str, set[int]] | None = None,
    ) -> dict[str, list[PerItemOutcome]]:
        """Evaluate an already-persisted artifact directory via REPRODUCE/eval-candidate path."""
        import torch

        plan = plan_eval_offload(
            topo,
            self.hardware,
            force_dtype=self.force_dtype,
            extra_cpu_offload_fraction=self.extra_cpu_offload_fraction,
        )
        weight_stream = codec.stream_reference_weights(artifact_dir, topo)
        model = _hydrate_clean_model(
            model_dir,
            topo,
            device=plan.device,
            dtype_str=plan.eval_dtype,
            weight_batches=weight_stream,
            layer_device_map=plan.layer_device_map,
        )
        eff_dev = plan.device if torch.cuda.is_available() else "cpu"
        samples_by_task = (
            {
                t: sorted(int(d) for d in doc_ids_by_task[t])
                for t in tasks
                if doc_ids_by_task and t in doc_ids_by_task and doc_ids_by_task[t]
            }
            if doc_ids_by_task
            else None
        )
        try:
            res = self._run_lm_eval_on_model(
                model,
                model_dir,
                tasks,
                limit=None if samples_by_task else limit,
                samples_by_task=samples_by_task or None,
                target_device=eff_dev,
            )
            if doc_ids_by_task:
                for k, v in list(res.items()):
                    if k in doc_ids_by_task:
                        res[k] = [it for it in v if it.doc_id in doc_ids_by_task[k]]
            return res
        finally:
            self.shm_stage.evict_all()
            m_ref = model
            del model
            _release_hydrated_model(m_ref)
            del m_ref
            _release_host_and_cuda_memory()

    def score_items_for_exam(
        self,
        model_source: str,
        topo: ModelTopology,
        tasks: Sequence[str],
        doc_ids_by_task: dict[str, set[int]] | None = None,
        *,
        codec: QuantCodec | None = None,
        candidate: RawCandidateHandle | None = None,
        limit: int | None = None,
    ) -> dict[str, list[ExamItemRecord]]:
        if codec is not None and candidate is not None:
            raw = self.evaluate_artifact_dir(
                Path(model_source),
                candidate,
                codec,
                topo,
                tasks,
                limit=limit,
                doc_ids_by_task=doc_ids_by_task,
            ) if isinstance(candidate, Path) else self.evaluate_candidate(
                codec, candidate, topo, tasks, {}, limit=limit, doc_ids_by_task=doc_ids_by_task
            )[0]
        else:
            raw = self.evaluate_baseline(
                model_source, topo, tasks, limit=limit, doc_ids_by_task=doc_ids_by_task
            )

        out: dict[str, list[ExamItemRecord]] = {}
        for tname, outcomes in raw.items():
            out[tname] = [
                ExamItemRecord(
                    task_id=it.task_id,
                    doc_id=it.doc_id,
                    prompt_sha256_64=it.prompt_sha256_64,
                    correct=it.correct,
                    chance=it.chance,
                    stratum=it.stratum,
                )
                for it in outcomes
            ]
        return out
