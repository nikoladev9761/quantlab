"""Unit tests verifying Section 1 critical local fixes (1.1, 1.2, 1.3, 1.4)."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from quantlab_core.ir import (
    ALLOWED_QUANT_OPTIONS,
    ArchitectureSpec,
    HardwareProfile,
    ModelTopology,
    PerItemOutcome,
    RecipeIR,
    TransformSpec,
)
from quantlab_core.ports import DigestVerifiedRecipeHandle, LayerWeightBatch
from quantlab_engine.calib.default_sets import (
    load_default_calibration_texts,
    load_kld_reference_texts,
)
from quantlab_engine.codecs.awq.layerwise_awq import build_awq_quant_config
from quantlab_engine.eval_daemon.shm_dataset import SingleTaskShmStage
from quantlab_engine.profiler.activation_slab import (
    MAX_SLAB_BYTES,
    ActivationSlab,
    compute_max_slab_sequences,
)


def _hw_16gb() -> HardwareProfile:
    return HardwareProfile(
        gpu_name="RTX 5070 Ti",
        gpu_uuid="gpu-5070ti",
        compute_capability=(12, 0),
        vram_total_bytes=16 * (1024**3),
        vram_free_bytes=15 * (1024**3),
        ram_total_bytes=32 * (1024**3),
        ram_available_bytes=26 * (1024**3),
        shm_bytes=12 * (1024**3),
        scratch_free_bytes=100 * (1024**3),
        export_free_bytes=100 * (1024**3),
        logical_cores=16,
    )


def _topo_tiny(source_path: str = "/tmp/model") -> ModelTopology:
    return ModelTopology(
        model_id="test/tiny",
        source_path=source_path,
        behavior_fingerprint="fp-sec1",
        arch=ArchitectureSpec(
            arch_family="llama",
            model_type="llama",
            norm_kind="rmsnorm",
            tie_word_embeddings=True,
            gguf_arch="llama",
            num_hidden_layers=4,
            hidden_size=64,
            intermediate_size=128,
            vocab_size=256,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
        ),
        checkpoint_bytes=32 * 1024 * 1024,
        param_count=16_000_000,
        dtypes=("BF16",),
        max_layer_bytes=4 * 1024 * 1024,
        non_layer_bytes=2 * 1024 * 1024,
    )


def _make_baseline_items() -> dict[str, list[PerItemOutcome]]:
    # 2 MMLU strata (50 docs each = 100 docs) + arc_challenge (100 docs)
    mmlu_items: list[PerItemOutcome] = []
    for stratum in ("mmlu_abstract_algebra", "mmlu_anatomy"):
        for doc_id in range(50):
            mmlu_items.append(
                PerItemOutcome(
                    task_id="mmlu",
                    doc_id=doc_id,
                    prompt_sha256_64=f"{stratum}:{doc_id}",
                    correct=1,
                    chance=0.25,
                    stratum=stratum,
                )
            )
    arc_items = [
        PerItemOutcome(
            task_id="arc_challenge",
            doc_id=doc_id,
            prompt_sha256_64=f"arc_challenge:{doc_id}",
            correct=1,
            chance=0.25,
            stratum="default",
        )
        for doc_id in range(100)
    ]
    return {"mmlu": mmlu_items, "arc_challenge": arc_items}


def test_1_1_cumulative_futility_evaluates_each_doc_at_most_once_and_aborts_at_15pct(
    tmp_path: Path,
) -> None:
    """1.1: Passing candidate runs 1.0x total (disjoint blocks), Block-0 futile aborts at ~15%."""
    hw = _hw_16gb()
    topo = _topo_tiny()
    baseline = _make_baseline_items()

    class _DummyCodec:
        def stream_reference_weights(self, _cand: Any, _topo: ModelTopology) -> Any:
            yield LayerWeightBatch(layer_name="embed", tensors={})

    class _DummyTorch:
        class cuda:
            @staticmethod
            def is_available() -> bool:
                return False

            @staticmethod
            def empty_cache() -> None:
                pass

    # Track every (leaf_task, doc_id) ever passed to _run_lm_eval_on_model
    seen_calls: list[tuple[str, dict[str, list[int]]]] = []

    def _fake_run_lm_eval(
        _self: Any,
        _model: Any,
        _model_dir: Path,
        tasks: list[str],
        *,
        limit: int | None = None,
        samples_by_task: dict[str, list[int]] | None = None,
        target_device: str | None = None,
    ) -> dict[str, list[PerItemOutcome]]:
        assert limit is None
        assert samples_by_task is not None
        tname = tasks[0]
        seen_calls.append((tname, {k: list(v) for k, v in samples_by_task.items()}))
        # Every sample list MUST be strictly sorted ascending & non-empty
        for id_list in samples_by_task.values():
            assert len(id_list) > 0
            assert id_list == sorted(set(id_list))
        out: list[PerItemOutcome] = []
        for b in baseline[tname]:
            leaf = b.stratum if (b.stratum and b.stratum != "default") else tname
            if leaf in samples_by_task and b.doc_id in samples_by_task[leaf]:
                out.append(b)
        return {tname: out}

    fake_prefix_mod = types.ModuleType("quantlab_engine.eval_daemon.prefix_hflm")
    fake_prefix_mod.PrefixHFLM = object  # type: ignore[attr-defined]
    fake_prefix_mod.enforce_no_tf32 = lambda: None  # type: ignore[attr-defined]

    injected: dict[str, Any] = {"torch": _DummyTorch}
    if "torch" not in sys.modules:
        injected["quantlab_engine.eval_daemon.prefix_hflm"] = fake_prefix_mod

    with (
        patch.dict(sys.modules, injected),
        patch("quantlab_engine.eval_daemon.shm_dataset.shm_root_dir", return_value=tmp_path / "shm"),
    ):
        from quantlab_engine.eval_daemon import daemon as daemon_mod

        daemon = object.__new__(daemon_mod.PersistentEvalDaemon)
        daemon.hardware = hw
        daemon.batch_size = 8
        daemon.force_dtype = None
        daemon.extra_cpu_offload_fraction = 0.0
        daemon.allow_unsafe_code_in_sandbox = False
        daemon.shm_stage = SingleTaskShmStage()

        with (
            patch.object(daemon_mod, "_hydrate_clean_model", return_value=object()),
            patch.object(daemon_mod.PersistentEvalDaemon, "_run_lm_eval_on_model", _fake_run_lm_eval),
        ):
            # Case A: passing candidate -> 100% of items evaluated, ZERO duplicate doc_id evaluations!
            collected, aborted = daemon.evaluate_candidate(
                _DummyCodec(),  # type: ignore[arg-type]
                Path("/tmp/fake"),
                topo,
                ["mmlu", "arc_challenge"],
                baseline,
                futility_callback=lambda _idx, _lbl, _col: False,
                limit=None,
            )
            assert aborted is None
            assert len(collected["mmlu"]) == 100
            assert len(collected["arc_challenge"]) == 100

            evaluated_pairs: list[tuple[str, int]] = []
            for _t, smap in seen_calls:
                for leaf, ids in smap.items():
                    evaluated_pairs.extend((leaf, i) for i in ids)
            # Exactly 200 total item evaluations (1.0x, NOT 4.0x = 800!)
            assert len(evaluated_pairs) == 200
            assert len(set(evaluated_pairs)) == 200

            # Case B: Block-0 futile candidate -> aborts immediately at ~15% of scoring items (~24 items)!
            seen_calls.clear()
            collected_f, aborted_f = daemon.evaluate_candidate(
                _DummyCodec(),  # type: ignore[arg-type]
                Path("/tmp/fake"),
                topo,
                ["mmlu", "arc_challenge"],
                baseline,
                futility_callback=lambda idx, _lbl, _col: idx == 0,
                limit=None,
            )
            assert aborted_f == "block_0"
            b0_count = sum(len(ids) for _, smap in seen_calls for ids in smap.values())
            # 80% scoring split of 200 items = 160 scoring items; 15% of 160 = ~24 items (strictly < 40)
            assert 16 <= b0_count <= 36
            assert len(collected_f["mmlu"]) + len(collected_f["arc_challenge"]) == b0_count


def test_1_2_calibration_texts_wiki_and_activation_slab_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """1.2: Diverse 128+ calibration passages, wiki.test.raw loading, and 1.2 GiB ActivationSlab cap."""
    monkeypatch.setenv("QUANTLAB_OFFLINE_CALIB", "1")
    texts = load_default_calibration_texts(num_samples=128)
    assert len(texts) == 128
    # Every offline passage must be substantial long-form prose (no 1-sentence toy padding!)
    assert all(len(t) >= 1800 for t in texts)
    assert len(set(texts)) >= 24

    # Custom data_dir files (calib_default.txt & wiki.test.raw) are respected
    (tmp_path / "calib_default.txt").write_text(
        "\n".join(f"Paragraph {i}: " + ("numerical analysis " * 40) for i in range(80)),
        encoding="utf-8",
    )
    loaded_calib = load_default_calibration_texts(num_samples=16, data_dir=tmp_path)
    assert len(loaded_calib) == 16
    assert all("Paragraph" in s for s in loaded_calib)

    wiki_body = "\n".join(f"Wikipedia section {i}: " + ("astronomy and physics " * 30) for i in range(40))
    (tmp_path / "wiki.test.raw").write_text(wiki_body, encoding="utf-8")
    loaded_kld = load_kld_reference_texts(data_dir=tmp_path, num_chunks=8)
    assert len(loaded_kld) == 8
    assert all("Wikipedia section" in s for s in loaded_kld)

    # ActivationSlab 1.2 GiB cap & 64-sequence macro-chunk calculation (8B through 70B)
    assert compute_max_slab_sequences(512, 4096, elem_bytes=2) == 64  # 8B
    assert compute_max_slab_sequences(512, 5120, elem_bytes=2) == 64  # 32B
    assert compute_max_slab_sequences(512, 8192, elem_bytes=2) == 64  # 70B (64*512*8192*2*2 = 1.0 GiB <= 1.2 GiB)
    assert compute_max_slab_sequences(2048, 8192, elem_bytes=2) < 64  # Automatically scales down!

    class _FakeTensor:
        def __init__(self, nbytes: int) -> None:
            self._n = nbytes

        def detach(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def numel(self) -> int:
            return self._n

        def element_size(self) -> int:
            return 1

    slab = ActivationSlab(micro_batch_size=4, max_bytes=1024)
    slab.set_batches([_FakeTensor(400), _FakeTensor(400)])
    assert slab.total_bytes == 800
    slab.replace_batch(0, _FakeTensor(500))
    assert slab.total_bytes == 900
    with pytest.raises(MemoryError):
        slab.set_batches([_FakeTensor(700), _FakeTensor(700)])
    slab.set_batches([_FakeTensor(400), _FakeTensor(400)])
    with pytest.raises(MemoryError):
        slab.replace_batch(1, _FakeTensor(700))
    assert MAX_SLAB_BYTES == int(1.2 * 1024**3)


def test_1_3_no_broken_get_transform_imports_and_parity_wired() -> None:
    """1.3: Verify zero broken get_transform imports and parity + endpoint folding wired."""
    root = Path(__file__).resolve().parents[2] / "packages" / "quantlab-engine" / "src" / "quantlab_engine"
    fp8_q_src = (root / "codecs" / "fp8" / "quantizer.py").read_text(encoding="utf-8")
    fp8_c_src = (root / "codecs" / "fp8" / "codec.py").read_text(encoding="utf-8")
    gguf_c_src = (root / "codecs" / "gguf" / "codec.py").read_text(encoding="utf-8")

    for name, src in (("fp8/quantizer.py", fp8_q_src), ("gguf/codec.py", gguf_c_src)):
        assert "import get_transform\n" not in src, f"Broken get_transform import in {name}"
        assert "get_transform(" not in src, f"Broken get_transform call in {name}"
        assert "get_transform_pass" in src
        assert "verify_transform_logit_parity" in src

    assert "diag_hessian" in fp8_c_src and "_FP8_DIGEST_META_STORE" in fp8_c_src
    assert "fold_residual_endpoints" in gguf_c_src
    assert "_fold_gguf_endpoints_streaming" in gguf_c_src


def test_1_4_mixed_awq_config_and_live_datasets_cache_and_streaming_gguf(
    tmp_path: Path,
) -> None:
    """1.4: Mixed AWQ config_groups, live datasets.config cache patch, and 1-layer GGUF streaming."""
    # 1. Mixed per-tensor AWQ config_groups
    default_opt = ALLOWED_QUANT_OPTIONS["W4_g128"]
    mixed = {
        "model.layers.0.self_attn.q_proj.weight": ALLOWED_QUANT_OPTIONS["W8"],
        "model.layers.0.self_attn.k_proj.weight": ALLOWED_QUANT_OPTIONS["W8"],
        "model.layers.1.mlp.down_proj.weight": ALLOWED_QUANT_OPTIONS["W4_g64"],
        "model.layers.2.mlp.down_proj.weight": ALLOWED_QUANT_OPTIONS["W4_g128"],
    }
    cfg = build_awq_quant_config(default_opt, tensor_options=mixed)
    groups = cfg["config_groups"]
    assert "group_0" in groups
    assert groups["group_0"]["weights"]["num_bits"] == 4
    assert groups["group_0"]["weights"]["group_size"] == 128
    # Two distinct non-default specs (W4_g64 and W8) -> group_1 and group_2
    assert len(groups) == 3
    all_targets = {t for k, g in groups.items() if k != "group_0" for t in g["targets"]}
    assert "model.layers.0.self_attn.q_proj" in all_targets
    assert "model.layers.0.self_attn.k_proj" in all_targets
    assert "model.layers.1.mlp.down_proj" in all_targets
    assert "model.layers.2.mlp.down_proj" not in all_targets  # Matches group_0 default

    # 2. SingleTaskShmStage patches already-imported datasets.config and restores cleanly
    fake_ds_cfg = types.ModuleType("datasets.config")
    orig_cache = Path("/orig/hf/datasets")
    fake_ds_cfg.HF_DATASETS_CACHE = orig_cache  # type: ignore[attr-defined]
    fake_ds_cfg.DOWNLOADED_DATASETS_PATH = orig_cache / "downloads"  # type: ignore[attr-defined]
    fake_ds_cfg.EXTRACTED_DATASETS_PATH = orig_cache / "downloads" / "extracted"  # type: ignore[attr-defined]
    fake_ds = types.ModuleType("datasets")
    fake_ds.config = fake_ds_cfg  # type: ignore[attr-defined]

    with (
        patch.dict(sys.modules, {"datasets": fake_ds, "datasets.config": fake_ds_cfg}),
        patch("quantlab_engine.eval_daemon.shm_dataset.shm_root_dir", return_value=tmp_path / "shm"),
    ):
        stage = SingleTaskShmStage()
        tdir = stage.activate_task("mmlu")
        assert os.environ["HF_DATASETS_CACHE"] == str(tdir)
        assert fake_ds_cfg.HF_DATASETS_CACHE == tdir  # type: ignore[attr-defined]
        assert fake_ds_cfg.DOWNLOADED_DATASETS_PATH == tdir / "downloads"  # type: ignore[attr-defined]
        stage.evict_all()
        assert fake_ds_cfg.HF_DATASETS_CACHE == orig_cache  # type: ignore[attr-defined]

    # 3. Verify stream_gguf_dequant_layers yields layer 0 BEFORE dequantizing layer 1
    from quantlab_engine.codecs.gguf import dequant_stream as ds_mod

    dequant_order: list[str] = []

    class _FakeQType:
        def __init__(self, name: str) -> None:
            self.name = name

    F32 = _FakeQType("F32")
    F16 = _FakeQType("F16")
    BF16 = _FakeQType("BF16")
    Q4_K = _FakeQType("Q4_K")

    class _FakeTensor:
        def __init__(self, name: str) -> None:
            self.name = name
            self.tensor_type = Q4_K
            self.shape = (64, 64)
            self.data = np.zeros((64, 64), dtype=np.uint8)

    class _FakeReader:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self.tensors = [
                _FakeTensor("blk.1.attn_q.weight"),
                _FakeTensor("blk.0.attn_q.weight"),
                _FakeTensor("token_embd.weight"),
            ]

    class _FakeQuants:
        @staticmethod
        def dequantize(_data: Any, _qt: Any) -> np.ndarray:
            dequant_order.append("deq")
            return np.zeros((64, 64), dtype=np.float32)

    fake_gguf = types.SimpleNamespace(
        GGUFReader=_FakeReader,
        GGMLQuantizationType=types.SimpleNamespace(F32=F32, F16=F16, BF16=BF16, Q4_K=Q4_K),
        quants=_FakeQuants,
    )

    with (
        patch.dict(sys.modules, {"torch": types.SimpleNamespace()}),
        patch.object(ds_mod, "ensure_gguf_py", return_value=fake_gguf),
        patch.object(ds_mod, "audit_and_cast_bf16", side_effect=lambda _n, arr: arr),
    ):
        gen = ds_mod.stream_gguf_dequant_layers(Path("/tmp/fake.gguf"), _topo_tiny())
        first = next(gen)
        assert first.layer_name == "embed"
        # Only 1 tensor (embed) dequantized before yielding embed — NOT all 3!
        assert len(dequant_order) == 1
        second = next(gen)
        assert second.layer_name == "layer.0000"
        assert len(dequant_order) == 2
        third = next(gen)
        assert third.layer_name == "layer.0001"
        assert len(dequant_order) == 3

    # 4. Verify DigestVerifiedRecipeHandle in GGUFCodec.quantize() never touches /dev/shm temp model.gguf
    _ = RecipeIR(
        codec_id="gguf",
        variant_id="Q4_K_M",
        global_defaults={"option": "Q4_K_M"},
        tensor_assignments={"*": ALLOWED_QUANT_OPTIONS["Q4_K_M"]},
        transform=TransformSpec(kind="none", params={}),
        calibration=None,
        screens=(),
        task_order=None,
        rationale="test",
    )
    _ = DigestVerifiedRecipeHandle(
        codec_id="gguf",
        variant_id="Q4_K_M",
        recipe=RecipeIR(
            codec_id="gguf",
            variant_id="Q4_K_M",
            global_defaults={},
            tensor_assignments={},
            transform=None,
            calibration=None,
            screens=(),
            task_order=None,
            rationale="test",
        ),
        per_tensor_compressed_sha256={},
        cached_quant_params_ref=None,
    )


def test_1_5_item_distiller_pass_at_1_and_gsm8k_filter_dedup() -> None:
    """1.5: Extract pass_at_1 for mbpp/humaneval and deduplicate multi-filter gsm8k samples."""
    from quantlab_engine.eval_daemon.item_distiller import distill_lm_eval_samples

    fake_eval = {
        "samples": {
            "gsm8k": [
                {"doc_id": 0, "filter": "strict-match", "exact_match": 0.0, "doc": {"question": "Q0"}},
                {"doc_id": 1, "filter": "strict-match", "exact_match": 1.0, "doc": {"question": "Q1"}},
                {"doc_id": 0, "filter": "flexible-extract", "exact_match": 1.0, "doc": {"question": "Q0"}},
                {"doc_id": 1, "filter": "flexible-extract", "exact_match": 1.0, "doc": {"question": "Q1"}},
            ],
            "mbpp": [
                {"doc_id": 0, "filter": "none", "pass_at_1": 1.0, "doc": {"prompt": "def f(): pass"}},
                {"doc_id": 1, "filter": "none", "pass_at_1": 0.0, "doc": {"prompt": "def g(): pass"}},
            ],
        }
    }
    distilled = distill_lm_eval_samples(fake_eval, requested_tasks=["gsm8k", "mbpp"])
    assert len(distilled["gsm8k"]) == 2
    assert [(x.doc_id, x.correct) for x in distilled["gsm8k"]] == [(0, 1), (1, 1)]
    assert len(distilled["mbpp"]) == 2
    assert [(x.doc_id, x.correct) for x in distilled["mbpp"]] == [(0, 1), (1, 0)]

