"""Zero-Waste I/O helpers shared by codecs, profiler, and export staging (§4.2, §6.3)."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import struct
import time
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path
from typing import Any, Literal

from quantlab_core.ir.recipe import PersistenceProfile
from quantlab_core.ir.topology import HardwareProfile, ModelTopology

CHUNK_64_MIB = 64 * 1024 * 1024
MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024
_POSIX_FADV_DONTNEED = getattr(os, "POSIX_FADV_DONTNEED", 4)


def _fdatasync_best_effort(fd: int) -> None:
    """Flush dirty kernel pages before POSIX_FADV_DONTNEED on Linux write streams."""
    fdatasync = getattr(os, "fdatasync", None)
    if fdatasync is None:
        return
    with suppress(OSError):
        fdatasync(fd)


def _write_all_safe(f_out: Any, data: bytes | memoryview) -> None:
    """Write data to an unbuffered binary stream safely, falling back to 4 MiB slices on ENOMEM."""
    mv = memoryview(data)
    written = 0
    while written < len(mv):
        chunk = mv[written:]
        try:
            n = f_out.write(chunk)
            if not n:
                raise OSError("Short write (0 bytes written)")
            written += int(n)
        except OSError as exc:
            if exc.errno != errno.ENOMEM:
                raise
            sub = 4 * 1024 * 1024
            sub_slice = chunk[:sub]
            sub_done = 0
            while sub_done < len(sub_slice):
                sn = f_out.write(sub_slice[sub_done:])
                if not sn:
                    raise OSError("Short write during ENOMEM fallback") from exc
                sub_done += int(sn)
            written += sub_done


def posix_fadvise_dontneed(fd: int, offset: int, length: int) -> None:
    """Drop Linux kernel page-cache pages after sequential I/O (§4.2 Mechanism 4)."""
    fadv = getattr(os, "posix_fadvise", None)
    if fadv is None or length <= 0:
        return
    try:
        fadv(fd, offset, length, _POSIX_FADV_DONTNEED)
    except OSError:
        pass


def set_oom_score_adj(score: int = 1000) -> bool:
    """Set /proc/self/oom_score_adj so stage spikes never crash the host (§6.3)."""
    try:
        Path("/proc/self/oom_score_adj").write_text(str(score), encoding="utf-8")
        return True
    except OSError:
        return False


def enforce_stage_vram_cap(hw: HardwareProfile, device: int = 0) -> float | None:
    """Enforce V_use cap via torch.cuda.set_per_process_memory_fraction (§6.1)."""
    import torch

    if not torch.cuda.is_available() or hw.vram_total_bytes <= 0:
        return None
    frac = hw.v_use_bytes / float(hw.vram_total_bytes)
    frac = max(0.10, min(0.96, frac))
    with suppress(RuntimeError):
        torch.cuda.set_per_process_memory_fraction(frac, device=device)
    return frac


def stream_copy_dontneed(
    src: Path,
    dst: Path,
    *,
    chunk_bytes: int = CHUNK_64_MIB,
    fsync_dst: bool = True,
) -> tuple[int, str]:
    """Stream src -> dst in 64 MiB chunks with POSIX_FADV_DONTNEED and return (size, sha256)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    hasher = hashlib.sha256()
    total = 0
    eff_chunk = max(1024 * 1024, int(chunk_bytes))
    with src.open("rb") as f_in, dst.open("wb", buffering=0) as f_out:
        in_fd = f_in.fileno()
        out_fd = f_out.fileno()
        in_off = 0
        out_off = 0
        while True:
            buf = f_in.read(eff_chunk)
            if not buf:
                break
            _write_all_safe(f_out, buf)
            hasher.update(buf)
            n = len(buf)
            total += n
            posix_fadvise_dontneed(in_fd, in_off, n)
            _fdatasync_best_effort(out_fd)
            posix_fadvise_dontneed(out_fd, out_off, n)
            in_off += n
            out_off += n
        if fsync_dst:
            os.fsync(out_fd)
    return total, hasher.hexdigest()


def sha256_file_dontneed(path: Path, *, chunk_bytes: int = CHUNK_64_MIB) -> str:
    """Compute SHA-256 sequentially in 64 MiB chunks dropping read cache."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        fd = fh.fileno()
        off = 0
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            hasher.update(buf)
            posix_fadvise_dontneed(fd, off, len(buf))
            off += len(buf)
    return hasher.hexdigest()


def tensor_sha256(tensor: Any) -> str:
    """Compute canonical SHA-256 over a torch.Tensor or numpy.ndarray without disk I/O."""
    import numpy as np

    if hasattr(tensor, "detach"):
        t = tensor.detach().cpu().contiguous()
        dtype_name = str(t.dtype)
        shape = tuple(int(x) for x in t.shape)
        if dtype_name == "torch.bfloat16":
            import torch
            arr_bytes = t.view(torch.uint16).numpy().tobytes()
        elif dtype_name == "torch.float8_e4m3fn":
            import torch
            arr_bytes = t.view(torch.uint8).numpy().tobytes()
        else:
            arr_bytes = t.numpy().tobytes()
    else:
        arr = np.ascontiguousarray(tensor)
        dtype_name = str(arr.dtype)
        shape = tuple(int(x) for x in arr.shape)
        arr_bytes = arr.tobytes()

    h = hashlib.sha256()
    h.update(f"{dtype_name}:{shape}:".encode())
    h.update(arr_bytes)
    return h.hexdigest()


def os_replace_with_retry(src: Path, dst: Path, *, retries: int = 5) -> None:
    """Atomic os.replace() with exponential backoff (100..1600 ms) for 9P/Defender locks (§4.2)."""
    delays_ms = (100, 200, 400, 800, 1600)
    last_exc: OSError | None = None
    for attempt in range(retries + 1):
        try:
            os.replace(src, dst)
            return
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EPERM, errno.EBUSY) and not isinstance(
                exc, PermissionError
            ):
                raise
            last_exc = exc
            if attempt >= retries:
                break
            delay = delays_ms[min(attempt, len(delays_ms) - 1)] / 1000.0
            time.sleep(delay)
    if last_exc is not None:
        raise last_exc


def shm_root_dir() -> Path:
    """Return writable /dev/shm/quantlab (falling back to /tmp/quantlab or temp if absent)."""
    shm = Path("/dev/shm/quantlab")
    if Path("/dev/shm").exists():
        try:
            shm.mkdir(parents=True, exist_ok=True)
            if os.access(shm, os.W_OK):
                return shm
        except OSError:
            pass
    tmp = Path("/tmp/quantlab/shm")
    tmp.mkdir(parents=True, exist_ok=True)
    return tmp


def choose_handle_mode(
    s_cand_bytes: int,
    eval_ram_bytes: int,
    hw: HardwareProfile,
    persistence: PersistenceProfile,
    *,
    shm_dataset_bytes: int = 250 * 1024**2,
) -> Literal["shm_buffer", "digest_verified_recipe", "path"]:
    """Select ShmBufferHandle vs DigestVerifiedRecipeHandle per §4.2 Mechanism 1."""
    if persistence == PersistenceProfile.SPOT_RESILIENT:
        return "path"
    headroom = int(1.8 * 1024**3)
    needed = s_cand_bytes + eval_ram_bytes + shm_dataset_bytes + headroom
    limit = int(0.85 * hw.m_use_bytes)
    if hw.shm_bytes > s_cand_bytes + shm_dataset_bytes + 128 * 1024**2 and needed <= limit:
        return "shm_buffer"
    return "digest_verified_recipe"


def read_exact_chunked_dontneed(
    fh: Any,
    abs_off: int,
    nbytes: int,
    *,
    chunk_bytes: int = CHUNK_64_MIB,
) -> bytearray:
    """Read nbytes starting at abs_off in <=64 MiB chunks with per-chunk POSIX_FADV_DONTNEED (§4.2)."""
    buf = bytearray(nbytes)
    if nbytes <= 0:
        return buf
    fd = fh.fileno()
    eff_chunk = max(1, int(chunk_bytes))
    fh.seek(abs_off)
    mv = memoryview(buf)
    done = 0
    while done < nbytes:
        step = min(eff_chunk, nbytes - done)
        sub_done = 0
        while sub_done < step:
            got = fh.readinto(mv[done + sub_done : done + step])
            if not got:
                raise EOFError(
                    f"Unexpected EOF reading safetensors at offset {abs_off + done + sub_done} "
                    f"(expected {nbytes} bytes, got {done + sub_done})"
                )
            sub_done += int(got)
        posix_fadvise_dontneed(fd, abs_off + done, step)
        done += step
    return buf


_TORCH_TO_SAFETENSORS_DTYPE: dict[str, str] = {
    "bfloat16": "BF16",
    "float16": "F16",
    "float32": "F32",
    "float64": "F64",
    "int8": "I8",
    "uint8": "U8",
    "int16": "I16",
    "int32": "I32",
    "int64": "I64",
    "bool": "BOOL",
    "float8_e4m3fn": "F8_E4M3",
    "float8_e5m2": "F8_E5M2",
}


def _tensor_to_safetensors_meta_and_view(tensor: Any) -> tuple[str, list[int], memoryview]:
    """Return (safetensors_dtype, shape, contiguous uint8 memoryview) for a torch or numpy tensor."""
    import numpy as np

    if hasattr(tensor, "detach"):
        import torch

        t = tensor.detach().cpu().contiguous()
        dt_key = str(t.dtype).removeprefix("torch.")
        st_dtype = _TORCH_TO_SAFETENSORS_DTYPE.get(dt_key)
        if st_dtype is None:
            raise TypeError(f"Unsupported torch dtype for safetensors streaming: {t.dtype}")
        shape = [int(d) for d in t.shape]
        nbytes = int(t.numel() * t.element_size())
        if nbytes == 0:
            return st_dtype, shape, memoryview(b"")
        try:
            u8_arr = t.reshape(-1).view(torch.uint8).numpy()
            if u8_arr.nbytes == nbytes:
                return st_dtype, shape, memoryview(np.ascontiguousarray(u8_arr)).cast("B")
        except (AttributeError, TypeError, ValueError, RuntimeError):
            pass
        return st_dtype, shape, memoryview(np.ascontiguousarray(t.numpy())).cast("B")

    arr = np.ascontiguousarray(tensor)
    st_dtype = _TORCH_TO_SAFETENSORS_DTYPE.get(str(arr.dtype))
    if st_dtype is None:
        raise TypeError(f"Unsupported numpy dtype for safetensors streaming: {arr.dtype}")
    shape = [int(d) for d in arr.shape]
    return st_dtype, shape, memoryview(arr).cast("B")


MAX_SHARD_BYTES_4GIB = 4 * 1024**3


class ShardedSafetensorsWriter:
    """Bounded streaming safetensors shard writer emitting <= max_shard_bytes shards with DONTNEED."""

    def __init__(
        self,
        out_dir: Path,
        *,
        max_shard_bytes: int = MAX_SHARD_BYTES_4GIB,
        chunk_bytes: int = CHUNK_64_MIB,
    ) -> None:
        self.out_dir = out_dir
        self.max_shard_bytes = max(1, int(max_shard_bytes))
        self.chunk_bytes = max(1, int(chunk_bytes))
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._buf: dict[str, Any] = {}
        self._buf_bytes = 0
        self._shard_records: list[tuple[str, dict[str, str]]] = []
        self.weight_map: dict[str, str] = {}
        self.shard_paths: list[Path] = []
        self.file_sha256: dict[str, str] = {}
        self._finalized = False

    def add_tensor(self, name: str, tensor: Any) -> None:
        if self._finalized:
            raise RuntimeError("Cannot add tensors to ShardedSafetensorsWriter after finalize()")
        if hasattr(tensor, "detach"):
            t_cpu = tensor.detach().cpu().contiguous()
            nbytes = int(t_cpu.numel() * t_cpu.element_size())
        else:
            import numpy as np

            t_cpu = np.ascontiguousarray(tensor)
            nbytes = int(t_cpu.nbytes)
        if self._buf and (self._buf_bytes + nbytes > self.max_shard_bytes):
            self._flush_current(f"model-{len(self._shard_records) + 1:05d}.safetensors")
        self._buf[name] = t_cpu
        self._buf_bytes += nbytes

    def _flush_current(self, filename: str) -> None:
        if not self._buf:
            return
        part = self.out_dir / f".{filename}.part"
        final = self.out_dir / filename

        header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
        views: list[memoryview] = []
        cursor = 0
        for name in sorted(self._buf.keys()):
            st_dtype, shape, raw_mv = _tensor_to_safetensors_meta_and_view(self._buf[name])
            end = cursor + len(raw_mv)
            header[name] = {
                "dtype": st_dtype,
                "shape": shape,
                "data_offsets": [cursor, end],
            }
            views.append(raw_mv)
            cursor = end

        header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        pad = (-len(header_bytes)) % 8
        if pad:
            header_bytes += b" " * pad
        len_prefix = struct.pack("<Q", len(header_bytes))

        hasher = hashlib.sha256()
        eff_chunk = self.chunk_bytes
        try:
            with part.open("wb", buffering=0) as f_out:
                out_fd = f_out.fileno()
                evict_off = 0
                pending = 0

                def _write_slice(data: bytes | memoryview) -> None:
                    nonlocal evict_off, pending
                    mv = memoryview(data)
                    pos = 0
                    while pos < len(mv):
                        room = max(1, eff_chunk - pending)
                        piece = mv[pos : pos + room]
                        _write_all_safe(f_out, piece)
                        hasher.update(piece)
                        n = len(piece)
                        pos += n
                        pending += n
                        if pending >= eff_chunk:
                            _fdatasync_best_effort(out_fd)
                            posix_fadvise_dontneed(out_fd, evict_off, pending)
                            evict_off += pending
                            pending = 0

                _write_slice(len_prefix)
                _write_slice(header_bytes)
                for raw_mv in views:
                    if len(raw_mv) > 0:
                        _write_slice(raw_mv)

                os.fsync(out_fd)
                if pending > 0:
                    posix_fadvise_dontneed(out_fd, evict_off, pending)
        except Exception:
            part.unlink(missing_ok=True)
            raise

        os_replace_with_retry(part, final)
        self.file_sha256[filename] = hasher.hexdigest()
        self.shard_paths.append(final)
        shard_keys = dict.fromkeys(self._buf.keys(), filename)
        self.weight_map.update(shard_keys)
        self._shard_records.append((filename, shard_keys))
        self._buf.clear()
        self._buf_bytes = 0

    def finalize(self) -> list[Path]:
        if self._finalized:
            return self.shard_paths
        self._finalized = True

        if not self._shard_records:
            if not self._buf:
                return []
            self._flush_current("model.safetensors")
            return self.shard_paths

        if self._buf:
            self._flush_current(f"model-{len(self._shard_records) + 1:05d}.safetensors")

        n_shards = len(self.shard_paths)
        if n_shards > 1:
            renamed: list[Path] = []
            new_map: dict[str, str] = {}
            new_sha: dict[str, str] = {}
            for idx, (old_name, keys) in enumerate(self._shard_records, start=1):
                new_name = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
                old_path = self.out_dir / old_name
                new_path = self.out_dir / new_name
                if old_path != new_path:
                    os_replace_with_retry(old_path, new_path)
                renamed.append(new_path)
                new_sha[new_name] = self.file_sha256.pop(old_name)
                for k in keys:
                    new_map[k] = new_name
            self.shard_paths = renamed
            self.weight_map = new_map
            self.file_sha256.update(new_sha)

            idx_part = self.out_dir / ".model.safetensors.index.json.part"
            idx_final = self.out_dir / "model.safetensors.index.json"
            total_size = sum(p.stat().st_size for p in self.shard_paths)
            idx_part.write_text(
                json.dumps(
                    {
                        "metadata": {"total_size": total_size},
                        "weight_map": self.weight_map,
                    },
                    indent=2,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            os_replace_with_retry(idx_part, idx_final)
            self.file_sha256["model.safetensors.index.json"] = sha256_file_dontneed(idx_final)
        return self.shard_paths


_VISION_GROUP_PREFIXES: tuple[str, ...] = (
    "vision_tower.",
    "vision_model.",
    "visual.",
    "multi_modal_projector.",
    "mm_projector.",
    "vision_proj.",
    "image_newline",
    "vision_resampler.",
)


def _is_vision_tensor_name(name: str) -> bool:
    low = name.lower()
    return any(low.startswith(pref) or f".{pref}" in low for pref in _VISION_GROUP_PREFIXES)


def iter_safetensors_dir_layers(
    model_dir: Path,
    *,
    cast_fp32_to_bf16: bool = False,
    exclude_files: tuple[str, ...] = ("awq_scales.safetensors",),
    chunk_bytes: int = CHUNK_64_MIB,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Stream safetensors tensors from an arbitrary directory 1 layer group at a time (0 full-shard RAM load)."""
    import re

    import torch

    dtype_map = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "I32": torch.int32,
        "I64": torch.int64,
        "U8": torch.uint8,
        "I8": torch.int8,
        "F8_E4M3": getattr(torch, "float8_e4m3fn", torch.uint8),
    }
    layer_re = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.")
    shard_headers: dict[str, dict[str, tuple[str, tuple[int, ...], int, int]]] = {}
    groups: dict[str, list[tuple[str, str]]] = {}

    for shard_path in sorted(model_dir.glob("*.safetensors")):
        if shard_path.name in exclude_files:
            continue
        with shard_path.open("rb") as fh:
            hdr_len_bytes = fh.read(8)
            if len(hdr_len_bytes) != 8:
                continue
            (hlen,) = struct.unpack("<Q", hdr_len_bytes)
            if hlen <= 0 or hlen > MAX_SAFETENSORS_HEADER_BYTES:
                raise ValueError(f"Invalid safetensors header length {hlen} in {shard_path}")
            header = json.loads(fh.read(hlen).decode("utf-8"))
        data_base = 8 + hlen
        entries: dict[str, tuple[str, tuple[int, ...], int, int]] = {}
        for tname, meta in header.items():
            if tname == "__metadata__":
                continue
            off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            if off0 < 0 or off1 < off0:
                raise ValueError(f"Invalid data_offsets {[off0, off1]} for tensor {tname}")
            entries[tname] = (
                str(meta["dtype"]),
                tuple(int(d) for d in meta["shape"]),
                data_base + off0,
                off1 - off0,
            )
            if _is_vision_tensor_name(tname):
                gkey = "vision"
            else:
                m = layer_re.search(tname)
                gkey = (
                    f"layer.{int(m.group(1)):04d}"
                    if m
                    else (
                        "tail"
                        if (
                            "lm_head" in tname
                            or ("norm" in tname and "layers" not in tname)
                            or tname.endswith((".ln_f.weight", ".ln_f.bias"))
                        )
                        else "embed"
                    )
                )
            groups.setdefault(gkey, []).append((tname, shard_path.name))
        shard_headers[shard_path.name] = entries

    ordered_keys: list[str] = []
    if "embed" in groups:
        ordered_keys.append("embed")
    if "vision" in groups:
        ordered_keys.append("vision")
    ordered_keys.extend(sorted(k for k in groups if k.startswith("layer.")))
    if "tail" in groups:
        ordered_keys.append("tail")

    for gkey in ordered_keys:
        out_tensors: dict[str, Any] = {}
        by_shard: dict[str, list[str]] = {}
        for tname, sname in groups[gkey]:
            by_shard.setdefault(sname, []).append(tname)

        for sname, names in by_shard.items():
            spath = model_dir / sname
            smeta = shard_headers[sname]
            with spath.open("rb") as fh:
                for tname in names:
                    dt_str, shape, abs_off, nbytes = smeta[tname]
                    tdtype = dtype_map[dt_str]
                    if nbytes == 0:
                        tensor = torch.empty(shape, dtype=tdtype)
                    else:
                        arr = read_exact_chunked_dontneed(
                            fh, abs_off, nbytes, chunk_bytes=chunk_bytes
                        )
                        tensor = torch.frombuffer(arr, dtype=tdtype).clone().reshape(shape)
                    if cast_fp32_to_bf16 and tensor.dtype == torch.float32:
                        tensor = tensor.to(torch.bfloat16)
                    out_tensors[tname] = tensor
        yield gkey, out_tensors


def copy_model_non_weight_files(src_dir: Path, dst_dir: Path) -> dict[str, str]:
    """Copy config, tokenizer, and generation JSON files (skipping weight shards)."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied: dict[str, str] = {}
    skip_suffixes = (".safetensors", ".bin", ".pt", ".pth", ".gguf")
    for item in sorted(src_dir.iterdir()):
        if not item.is_file():
            continue
        if item.name.endswith(skip_suffixes) or item.name == "model.safetensors.index.json":
            continue
        out_file = dst_dir / item.name
        _, digest = stream_copy_dontneed(item, out_file)
        copied[item.name] = digest
    return copied


def iter_safetensors_layers(
    model_dir: Path,
    topo: ModelTopology,
    *,
    cast_fp32_to_bf16: bool = True,
    chunk_bytes: int = CHUNK_64_MIB,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Stream safetensors tensors grouped into (non_layer_head, layer.0, ..., non_layer_tail).

    Reads sequential byte slices directly from disk with POSIX_FADV_DONTNEED and performs
    in-RAM fp32 -> bf16 conversion when cast_fp32_to_bf16=True (zero disk duplicate copy).
    """
    import re

    import torch

    dtype_map = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "I32": torch.int32,
        "I64": torch.int64,
        "U8": torch.uint8,
        "I8": torch.int8,
        "F8_E4M3": getattr(torch, "float8_e4m3fn", torch.uint8),
    }

    layer_re = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.")
    # Map shard_file -> {tensor_name: (dtype, shape, abs_offset, nbytes)}
    shard_headers: dict[str, dict[str, tuple[str, tuple[int, ...], int, int]]] = {}
    for shard_name in topo.shard_files:
        shard_path = model_dir / shard_name
        with shard_path.open("rb") as fh:
            (hlen,) = struct.unpack("<Q", fh.read(8))
            if hlen <= 0 or hlen > MAX_SAFETENSORS_HEADER_BYTES:
                raise ValueError(f"Invalid safetensors header length {hlen} in {shard_path}")
            header = json.loads(fh.read(hlen).decode("utf-8"))
        data_base = 8 + hlen
        entries: dict[str, tuple[str, tuple[int, ...], int, int]] = {}
        for tname, meta in header.items():
            if tname == "__metadata__":
                continue
            off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            if off0 < 0 or off1 < off0:
                raise ValueError(f"Invalid data_offsets {[off0, off1]} for tensor {tname}")
            entries[tname] = (
                str(meta["dtype"]),
                tuple(int(d) for d in meta["shape"]),
                data_base + off0,
                off1 - off0,
            )
        shard_headers[shard_name] = entries

    groups: dict[str, list[tuple[str, str]]] = {}
    for tmeta in topo.tensors:
        if _is_vision_tensor_name(tmeta.name):
            gkey = "vision"
        else:
            m = layer_re.search(tmeta.name)
            gkey = (
                f"layer.{int(m.group(1)):04d}"
                if m
                else (
                    "tail"
                    if (
                        "lm_head" in tmeta.name
                        or ("norm" in tmeta.name and "layers" not in tmeta.name)
                        or tmeta.name.endswith((".ln_f.weight", ".ln_f.bias"))
                    )
                    else "embed"
                )
            )
        groups.setdefault(gkey, []).append((tmeta.name, tmeta.shard_file))

    ordered_keys: list[str] = []
    if "embed" in groups:
        ordered_keys.append("embed")
    if "vision" in groups:
        ordered_keys.append("vision")
    ordered_keys.extend(sorted(k for k in groups if k.startswith("layer.")))
    if "tail" in groups:
        ordered_keys.append("tail")

    for gkey in ordered_keys:
        out_tensors: dict[str, Any] = {}
        by_shard: dict[str, list[str]] = {}
        for tname, sname in groups[gkey]:
            by_shard.setdefault(sname, []).append(tname)

        for sname, names in by_shard.items():
            spath = model_dir / sname
            smeta = shard_headers[sname]
            with spath.open("rb") as fh:
                for tname in names:
                    dt_str, shape, abs_off, nbytes = smeta[tname]
                    tdtype = dtype_map[dt_str]
                    if nbytes == 0:
                        tensor = torch.empty(shape, dtype=tdtype)
                    else:
                        arr = read_exact_chunked_dontneed(
                            fh, abs_off, nbytes, chunk_bytes=chunk_bytes
                        )
                        tensor = torch.frombuffer(arr, dtype=tdtype).clone().reshape(shape)
                    if cast_fp32_to_bf16 and tensor.dtype == torch.float32:
                        tensor = tensor.to(torch.bfloat16)
                    out_tensors[tname] = tensor
        yield gkey, out_tensors


def resolve_model_source_dir(model_source: str, scratch_root: Path | None = None) -> Path:
    """Resolve local HF checkpoint dir or download an HF Hub repo ID into scratch cache."""
    from quantlab_core.inspect import is_hf_repo_id

    candidate = Path(model_source)
    if candidate.is_dir():
        return candidate
    if is_hf_repo_id(model_source):
        from huggingface_hub import snapshot_download

        repo_id = model_source.strip()
        if scratch_root is not None:
            cache_dir: str | None = str(scratch_root / "hf-cache" / "hub")
        else:
            hf_home = os.environ.get("HF_HOME")
            cache_dir = (
                os.environ.get("HUGGINGFACE_HUB_CACHE")
                or os.environ.get("HF_HUB_CACHE")
                or (str(Path(hf_home) / "hub") if hf_home else None)
            )
        token = os.environ.get("HF_TOKEN") or None
        ignore_non_safetensors = [
            "*.bin",
            "*.bin.index.json",
            "*.pt",
            "*.pth",
            "consolidated*",
            "*.msgpack",
            "*.h5",
            "*.ot",
            "original/*",
        ]
        # Prefer already-cached local safetensors snapshot with zero network traffic
        try:
            cached_dir = Path(
                snapshot_download(
                    repo_id=repo_id,
                    cache_dir=cache_dir,
                    token=token,
                    local_files_only=True,
                    ignore_patterns=ignore_non_safetensors,
                )
            )
            if (cached_dir / "config.json").is_file() and any(cached_dir.glob("*.safetensors")):
                return cached_dir
        except Exception:  # noqa: BLE001, S110 - fall through to online download if not cached
            pass

        local_dir = snapshot_download(
            repo_id=repo_id,
            cache_dir=cache_dir,
            token=token,
            ignore_patterns=ignore_non_safetensors,
        )
        return Path(local_dir)
    return candidate
