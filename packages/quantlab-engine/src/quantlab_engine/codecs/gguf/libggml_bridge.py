"""CFFI bridge to llama.cpp's shared libggml libraries for M0 checks and M1 distortion scoring."""

from __future__ import annotations

import ctypes
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from cffi import FFI

_CDEF = """
const char * ggml_type_name(int type);
size_t ggml_row_size(int type, int64_t ne);
size_t ggml_quantize_chunk(
    int type,
    const float * src,
    void * dst,
    int64_t start,
    int64_t nrows,
    int64_t n_per_row,
    const float * imatrix);
bool ggml_quantize_requires_imatrix(int type);
"""


@dataclass(frozen=True)
class LibGgmlHandle:
    ffi: FFI
    lib: object
    loaded_paths: tuple[Path, ...]
    type_ids: dict[str, int]

    def type_id(self, name: str) -> int:
        key = name.strip().upper()
        if key not in self.type_ids:
            raise ValueError(f"Unknown ggml type '{name}' in loaded libggml")
        return self.type_ids[key]

    def quantize_row_f32(self, type_name: str, row_f32: np.ndarray, imatrix: np.ndarray | None = None) -> bytes:
        arr = np.ascontiguousarray(row_f32, dtype=np.float32)
        if arr.ndim == 0:
            arr = arr.reshape(1, 1)
        if arr.ndim == 1:
            nrows, n_per_row = 1, int(arr.shape[0])
        else:
            nrows, n_per_row = int(np.prod(arr.shape[:-1])), int(arr.shape[-1])
        tid = self.type_id(type_name)
        out_bytes = int(self.lib.ggml_row_size(tid, n_per_row)) * nrows
        dst = self.ffi.new(f"uint8_t[{out_bytes}]")
        src_ptr = self.ffi.cast("const float *", arr.ctypes.data)
        imat_ptr = self.ffi.NULL
        if imatrix is not None:
            imat_arr = np.ascontiguousarray(imatrix, dtype=np.float32).reshape(-1)
            if imat_arr.shape[0] != n_per_row:
                raise ValueError(
                    f"imatrix length {imat_arr.shape[0]} != n_per_row {n_per_row} for '{type_name}'"
                )
            imat_ptr = self.ffi.cast("const float *", imat_arr.ctypes.data)
        written = int(self.lib.ggml_quantize_chunk(tid, src_ptr, dst, 0, nrows, n_per_row, imat_ptr))
        return bytes(self.ffi.buffer(dst, written))


_CACHED_HANDLE: LibGgmlHandle | None = None


def _candidate_lib_dirs() -> Iterable[Path]:
    env_dir = os.environ.get("QUANTLAB_LLAMA_DIR")
    if env_dir:
        yield Path(env_dir) / "lib"
        yield Path(env_dir)
    yield Path("/opt/llama.cpp/lib")
    yield Path("/usr/local/lib")


def load_libggml() -> LibGgmlHandle:
    """Load libggml-base / libggml-cpu / libggml shared libraries and bind core quant symbols."""
    global _CACHED_HANDLE
    if _CACHED_HANDLE is not None:
        return _CACHED_HANDLE

    lib_dir: Path | None = None
    for d in _candidate_lib_dirs():
        if (d / "libggml.so").exists() or (d / "libggml-base.so").exists():
            lib_dir = d
            break
    if lib_dir is None:
        raise FileNotFoundError("Could not locate libggml.so under QUANTLAB_LLAMA_DIR or /opt/llama.cpp/lib")

    loaded_paths: list[Path] = []
    # Preload dependency shared libs globally so libggml.so resolves all backend symbols cleanly
    for fname in ("libggml-base.so", "libggml-cpu.so", "libggml.so"):
        p = lib_dir / fname
        if p.exists():
            ctypes.CDLL(str(p), mode=ctypes.RTLD_GLOBAL)
            loaded_paths.append(p)

    ffi = FFI()
    ffi.cdef(_CDEF)
    lib = ffi.dlopen(str(lib_dir / "libggml.so"))

    # Query only valid non-deprecated ggml_type enum IDs (< GGML_TYPE_COUNT=44)
    # to avoid out-of-bounds reads in libggml's type_traits table.
    valid_type_ids = (
        0, 1, 2, 3, 6, 7, 8, 9,
        10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23,
        24, 25, 26, 27, 28, 29, 30,
        34, 35, 39, 40,
    )
    type_ids: dict[str, int] = {}
    for idx in valid_type_ids:
        raw_name = lib.ggml_type_name(idx)
        if raw_name != ffi.NULL:
            tname = ffi.string(raw_name).decode("ascii", errors="ignore").strip().upper()
            if tname and tname not in type_ids:
                type_ids[tname] = idx

    if "Q4_K" not in type_ids or "Q8_0" not in type_ids:
        raise RuntimeError(f"libggml loaded from {lib_dir}, but expected quant types missing: {sorted(type_ids)}")

    _CACHED_HANDLE = LibGgmlHandle(
        ffi=ffi,
        lib=lib,
        loaded_paths=tuple(loaded_paths),
        type_ids=type_ids,
    )
    return _CACHED_HANDLE


def verify_libggml_loaded() -> dict[str, object]:
    """Quick self-test verifying libggml symbols and Q4_K chunk quantization."""
    handle = load_libggml()
    row = np.linspace(-0.5, 0.5, 256, dtype=np.float32)
    qbytes = handle.quantize_row_f32("Q4_K", row)
    return {
        "loaded_paths": [str(p) for p in handle.loaded_paths],
        "q4_k_256_bytes": len(qbytes),
        "requires_imatrix_q4_k": bool(handle.lib.ggml_quantize_requires_imatrix(handle.type_id("Q4_K"))),
    }
