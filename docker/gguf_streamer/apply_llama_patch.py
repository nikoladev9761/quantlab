#!/usr/bin/env python3
"""Minimal, exact-anchor patch for llama.cpp to support zero-copy safetensors streaming quantization."""

from __future__ import annotations

import sys
from pathlib import Path


def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Expected exactly 1 match in {path}, found {count} for:\n{old[:120]}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8", newline="\n")


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")

    # 1. include/llama.h: declare streaming quantize entrypoint
    llama_h = root / "include" / "llama.h"
    replace_once(
        llama_h,
        """    // Returns 0 on success
    LLAMA_API uint32_t llama_model_quantize(
            const char * fname_inp,
            const char * fname_out,
            const llama_model_quantize_params * params);""",
        """    // Returns 0 on success
    LLAMA_API uint32_t llama_model_quantize(
            const char * fname_inp,
            const char * fname_out,
            const llama_model_quantize_params * params);

    // QuantLab streaming tensor reader callback (returns true on success)
    typedef bool (*llama_quantize_stream_read_fn)(
            const char * tensor_name,
            size_t offset_bytes,
            size_t size_bytes,
            void * dst_buf,
            void * user_data);

    // Returns 0 on success; reads metadata from fname_header_gguf and tensor payloads via read_fn
    LLAMA_API uint32_t llama_model_quantize_stream(
            const char * fname_header_gguf,
            const char * fname_out,
            const llama_model_quantize_params * params,
            llama_quantize_stream_read_fn read_fn,
            void * read_ud);""",
    )

    # 2. src/llama-model-loader.h: allow_header_only option on llama_tensor_weight & llama_model_loader
    ml_h = root / "src" / "llama-model-loader.h"
    replace_once(
        ml_h,
        """        llama_tensor_weight(const llama_file * file, uint16_t idx, const struct gguf_context * gguf_ctx, ggml_tensor * tensor) : idx(idx), tensor(tensor) {
            const int tensor_idx = gguf_find_tensor(gguf_ctx,  ggml_get_name(tensor));
            if (tensor_idx < 0) {
                throw std::runtime_error(format("tensor '%s' not found in the model", ggml_get_name(tensor)));
            }

            offs = gguf_get_data_offset(gguf_ctx) + gguf_get_tensor_offset(gguf_ctx, tensor_idx);
            if (offs + ggml_nbytes(tensor) < offs || offs + ggml_nbytes(tensor) > file->size()) {
                throw std::runtime_error(format("tensor '%s' data is not within the file bounds, model is corrupted or incomplete", ggml_get_name(tensor)));
            }
        }""",
        """        llama_tensor_weight(const llama_file * file, uint16_t idx, const struct gguf_context * gguf_ctx, ggml_tensor * tensor, bool allow_header_only = false) : idx(idx), tensor(tensor) {
            const int tensor_idx = gguf_find_tensor(gguf_ctx,  ggml_get_name(tensor));
            if (tensor_idx < 0) {
                throw std::runtime_error(format("tensor '%s' not found in the model", ggml_get_name(tensor)));
            }

            offs = gguf_get_data_offset(gguf_ctx) + gguf_get_tensor_offset(gguf_ctx, tensor_idx);
            if (!allow_header_only && (offs + ggml_nbytes(tensor) < offs || offs + ggml_nbytes(tensor) > file->size())) {
                throw std::runtime_error(format("tensor '%s' data is not within the file bounds, model is corrupted or incomplete", ggml_get_name(tensor)));
            }
        }""",
    )
    replace_once(
        ml_h,
        """        const llama_model_kv_override * param_overrides_p,
        const llama_model_tensor_buft_override * param_tensor_buft_overrides_p);""",
        """        const llama_model_kv_override * param_overrides_p,
        const llama_model_tensor_buft_override * param_tensor_buft_overrides_p,
        bool allow_header_only = false);""",
    )

    # 3. src/llama-model-loader.cpp: thread allow_header_only through constructor
    ml_cpp = root / "src" / "llama-model-loader.cpp"
    replace_once(
        ml_cpp,
        """        const llama_model_kv_override * param_overrides_p,
        const llama_model_tensor_buft_override * param_tensor_buft_overrides_p)
        : metadata(meta), set_tensor_data(set_tensor_data), set_tensor_data_ud(set_tensor_data_ud) {""",
        """        const llama_model_kv_override * param_overrides_p,
        const llama_model_tensor_buft_override * param_tensor_buft_overrides_p,
        bool allow_header_only)
        : metadata(meta), set_tensor_data(set_tensor_data), set_tensor_data_ud(set_tensor_data_ud) {""",
    )
    replace_once(
        ml_cpp,
        """            n_elements += ggml_nelements(cur);
            n_bytes    += ggml_nbytes(cur);
            weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), 0, metadata, cur));
        }
        auto paths = splits;""",
        """            n_elements += ggml_nelements(cur);
            n_bytes    += ggml_nbytes(cur);
            weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), 0, metadata, cur, allow_header_only));
        }
        auto paths = splits;""",
    )

    # 4. src/llama-quant.cpp: support streaming read callback in llama_model_quantize_impl
    lq_cpp = root / "src" / "llama-quant.cpp"
    replace_once(
        lq_cpp,
        """// main quantization driver
static void llama_model_quantize_impl(const std::string & fname_inp, const std::string & fname_out, const llama_model_quantize_params * params) {""",
        """// main quantization driver
static void llama_model_quantize_impl(const std::string & fname_inp, const std::string & fname_out, const llama_model_quantize_params * params, llama_quantize_stream_read_fn stream_read_fn = nullptr, void * stream_read_ud = nullptr) {""",
    )
    replace_once(
        lq_cpp,
        """#if defined(__linux__) || defined(_WIN32)
    constexpr llama_load_mode load_mode = LLAMA_LOAD_MODE_MMAP;
#else
    constexpr llama_load_mode load_mode = LLAMA_LOAD_MODE_NONE;
#endif

    const llama_model_kv_override * kv_overrides = params->kv_overrides;
    std::vector<std::string> splits = {};
    llama_model_loader ml(/*metadata*/ nullptr, /*set_tensor_data*/ nullptr, /*set_tensor_data_ud*/ nullptr,
        fname_inp, splits, /*file*/ nullptr, /*load_mode*/ load_mode, /*check_tensors*/ true, /*no_alloc*/ false, /*load_mtp*/ true, kv_overrides, nullptr);
    ml.init_mappings(false); // no prefetching""",
        """#if defined(__linux__) || defined(_WIN32)
    const llama_load_mode load_mode = stream_read_fn ? LLAMA_LOAD_MODE_NONE : LLAMA_LOAD_MODE_MMAP;
#else
    const llama_load_mode load_mode = LLAMA_LOAD_MODE_NONE;
#endif

    const llama_model_kv_override * kv_overrides = params->kv_overrides;
    std::vector<std::string> splits = {};
    llama_model_loader ml(/*metadata*/ nullptr, /*set_tensor_data*/ nullptr, /*set_tensor_data_ud*/ nullptr,
        fname_inp, splits, /*file*/ nullptr, /*load_mode*/ load_mode, /*check_tensors*/ !stream_read_fn, /*no_alloc*/ false, /*load_mtp*/ true, kv_overrides, nullptr, /*allow_header_only*/ stream_read_fn != nullptr);
    if (!stream_read_fn) {
        ml.init_mappings(false); // no prefetching
    }""",
    )
    replace_once(
        lq_cpp,
        """        // read a byte range of the current tensor
        auto load_range = [&](size_t offs, size_t size) -> const void * {
            if (!ml.use_mmap && read_data.size() < size) {
                read_data.resize(size);
            }
            return ml.load_data_range(weight, offs, size, read_data.data());
        };""",
        """        // read a byte range of the current tensor
        auto load_range = [&](size_t offs, size_t size) -> const void * {
            if (stream_read_fn) {
                if (read_data.size() < size) {
                    read_data.resize(size);
                }
                if (!stream_read_fn(ggml_get_name(tensor), offs, size, read_data.data(), stream_read_ud)) {
                    throw std::runtime_error(format("stream read failed for tensor '%s'", ggml_get_name(tensor)));
                }
                return read_data.data();
            }
            if (!ml.use_mmap && read_data.size() < size) {
                read_data.resize(size);
            }
            return ml.load_data_range(weight, offs, size, read_data.data());
        };""",
    )
    replace_once(
        lq_cpp,
        """uint32_t llama_model_quantize(const char * fname_inp, const char * fname_out, const llama_model_quantize_params * params) {
    try { llama_model_quantize_impl(fname_inp, fname_out, params); }
    catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to quantize: %s\\n", __func__, err.what());
        return 1;
    }

    return 0;
}""",
        """uint32_t llama_model_quantize(const char * fname_inp, const char * fname_out, const llama_model_quantize_params * params) {
    try { llama_model_quantize_impl(fname_inp, fname_out, params); }
    catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to quantize: %s\\n", __func__, err.what());
        return 1;
    }

    return 0;
}

uint32_t llama_model_quantize_stream(
        const char * fname_header_gguf,
        const char * fname_out,
        const llama_model_quantize_params * params,
        llama_quantize_stream_read_fn read_fn,
        void * read_ud) {
    try { llama_model_quantize_impl(fname_header_gguf, fname_out, params, read_fn, read_ud); }
    catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to stream-quantize: %s\\n", __func__, err.what());
        return 1;
    }

    return 0;
}""",
    )

    # 5. tools/quantize/CMakeLists.txt: add quantlab-gguf-streamer target
    q_cmake = root / "tools" / "quantize" / "CMakeLists.txt"
    text = q_cmake.read_text(encoding="utf-8")
    addition = """
# quantlab-gguf-streamer executable
set(TARGET quantlab-gguf-streamer)
add_executable(${TARGET} quantlab_gguf_streamer.cpp)
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
"""
    if "quantlab-gguf-streamer" not in text:
        q_cmake.write_text(text + addition, encoding="utf-8", newline="\n")

    print("Successfully patched llama.cpp for quantlab-gguf-streamer")


if __name__ == "__main__":
    main()
