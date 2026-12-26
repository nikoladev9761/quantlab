// In-tree QuantLab GGUF streamer: streams HF safetensors shards directly through
// llama.cpp's canonical tensor-type resolver and chunk quantizer with 0 B base GGUF.

#include "llama.h"
#include "ggml.h"
#include "imatrix-loader.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <clocale>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <list>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <vector>
#include <unistd.h>

namespace {

constexpr size_t kChunkReadBytes = 64ull * 1024 * 1024;
constexpr size_t kChunkWriteBytes = 64ull * 1024 * 1024;
constexpr size_t kMaxOpenFds = 4;

struct FtypeOption {
    const char * name;
    llama_ftype ftype;
    bool allowed_prod;
};

static const std::vector<FtypeOption> kFtypeOptions = {
    { "Q4_K_S",  LLAMA_FTYPE_MOSTLY_Q4_K_S,  true  },
    { "Q4_K_M",  LLAMA_FTYPE_MOSTLY_Q4_K_M,  true  },
    { "Q5_K_S",  LLAMA_FTYPE_MOSTLY_Q5_K_S,  true  },
    { "Q5_K_M",  LLAMA_FTYPE_MOSTLY_Q5_K_M,  true  },
    { "Q6_K",    LLAMA_FTYPE_MOSTLY_Q6_K,    true  },
    { "Q8_0",    LLAMA_FTYPE_MOSTLY_Q8_0,    true  },
    { "IQ4_NL",  LLAMA_FTYPE_MOSTLY_IQ4_NL,  true  },
    { "IQ4_XS",  LLAMA_FTYPE_MOSTLY_IQ4_XS,  true  },
    { "Q4_0",    LLAMA_FTYPE_MOSTLY_Q4_0,    true  },
    { "Q4_1",    LLAMA_FTYPE_MOSTLY_Q4_1,    true  },
    { "Q5_0",    LLAMA_FTYPE_MOSTLY_Q5_0,    true  },
    { "Q5_1",    LLAMA_FTYPE_MOSTLY_Q5_1,    true  },
    { "F16",     LLAMA_FTYPE_MOSTLY_F16,     true  },
    { "BF16",    LLAMA_FTYPE_MOSTLY_BF16,    true  },
    { "F32",     LLAMA_FTYPE_ALL_F32,        true  },
    // Sub-4-bit types: strictly forbidden unless --allow-sub4-test-only is passed
    { "Q2_K",    LLAMA_FTYPE_MOSTLY_Q2_K,    false },
    { "Q2_K_S",  LLAMA_FTYPE_MOSTLY_Q2_K_S,  false },
    { "Q3_K_S",  LLAMA_FTYPE_MOSTLY_Q3_K_S,  false },
    { "Q3_K_M",  LLAMA_FTYPE_MOSTLY_Q3_K_M,  false },
    { "Q3_K_L",  LLAMA_FTYPE_MOSTLY_Q3_K_L,  false },
    { "IQ2_XXS", LLAMA_FTYPE_MOSTLY_IQ2_XXS, false },
    { "IQ2_XS",  LLAMA_FTYPE_MOSTLY_IQ2_XS,  false },
    { "IQ2_S",   LLAMA_FTYPE_MOSTLY_IQ2_S,   false },
    { "IQ2_M",   LLAMA_FTYPE_MOSTLY_IQ2_M,   false },
    { "IQ3_XXS", LLAMA_FTYPE_MOSTLY_IQ3_XXS, false },
    { "IQ3_XS",  LLAMA_FTYPE_MOSTLY_IQ3_XS,  false },
    { "IQ3_S",   LLAMA_FTYPE_MOSTLY_IQ3_S,   false },
    { "IQ3_M",   LLAMA_FTYPE_MOSTLY_IQ3_M,   false },
    { "IQ1_S",   LLAMA_FTYPE_MOSTLY_IQ1_S,   false },
    { "IQ1_M",   LLAMA_FTYPE_MOSTLY_IQ1_M,   false },
    { "TQ1_0",   LLAMA_FTYPE_MOSTLY_TQ1_0,   false },
    { "TQ2_0",   LLAMA_FTYPE_MOSTLY_TQ2_0,   false },
};

static std::string to_upper(std::string s) {
    for (char & c : s) {
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    return s;
}

static bool is_sub4_ggml_type(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
            return true;
        default:
            return false;
    }
}

static ggml_type parse_ggml_type_name(const std::string & raw) {
    const std::string target = to_upper(raw);
    for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
        const char * name = ggml_type_name(static_cast<ggml_type>(i));
        if (name && to_upper(name) == target) {
            return static_cast<ggml_type>(i);
        }
    }
    return GGML_TYPE_COUNT;
}

static std::vector<uint8_t> decode_b64(const std::string & in) {
    static const int T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::vector<uint8_t> out;
    int val = 0, valb = -8;
    for (unsigned char c : in) {
        if (T[c] == -1) {
            if (c == '=') break;
            continue;
        }
        val = (val << 6) + T[c];
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

static size_t dtype_elem_bytes(const std::string & dt) {
    if (dt == "F32") return 4;
    if (dt == "BF16" || dt == "F16") return 2;
    if (dt == "F8_E4M3" || dt == "U8" || dt == "I8") return 1;
    throw std::runtime_error("Unsupported dtype in manifest: " + dt);
}

static void convert_dtype_buffer(
        const std::string & src_dt,
        const std::string & dst_dt,
        const uint8_t * src,
        uint8_t * dst,
        size_t n_elems) {
    if (src_dt == dst_dt) {
        std::memcpy(dst, src, n_elems * dtype_elem_bytes(dst_dt));
        return;
    }
    if (src_dt == "BF16" && dst_dt == "F32") {
        ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(src), reinterpret_cast<float *>(dst), static_cast<int64_t>(n_elems));
        return;
    }
    if (src_dt == "F16" && dst_dt == "F32") {
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(src), reinterpret_cast<float *>(dst), static_cast<int64_t>(n_elems));
        return;
    }
    if (src_dt == "F32" && dst_dt == "BF16") {
        ggml_fp32_to_bf16_row_ref(reinterpret_cast<const float *>(src), reinterpret_cast<ggml_bf16_t *>(dst), static_cast<int64_t>(n_elems));
        return;
    }
    if (src_dt == "F32" && dst_dt == "F16") {
        ggml_fp32_to_fp16_row(reinterpret_cast<const float *>(src), reinterpret_cast<ggml_fp16_t *>(dst), static_cast<int64_t>(n_elems));
        return;
    }
    if ((src_dt == "BF16" && dst_dt == "F16") || (src_dt == "F16" && dst_dt == "BF16")) {
        std::vector<float> tmp(n_elems);
        if (src_dt == "BF16") {
            ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(src), tmp.data(), static_cast<int64_t>(n_elems));
            ggml_fp32_to_fp16_row(tmp.data(), reinterpret_cast<ggml_fp16_t *>(dst), static_cast<int64_t>(n_elems));
        } else {
            ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(src), tmp.data(), static_cast<int64_t>(n_elems));
            ggml_fp32_to_bf16_row_ref(tmp.data(), reinterpret_cast<ggml_bf16_t *>(dst), static_cast<int64_t>(n_elems));
        }
        return;
    }
    throw std::runtime_error("Unsupported dtype conversion: " + src_dt + " -> " + dst_dt);
}

struct TensorSource {
    std::string kind;
    std::string shard;
    size_t data_offset = 0;
    size_t byte_length = 0;
    std::string src_dtype;
    std::string dst_dtype;
    std::vector<int64_t> shape;
    std::string transform = "none";
    int64_t n_head = 0;
    std::vector<uint8_t> inline_bytes;
};

class FdCache {
public:
    ~FdCache() {
        for (const auto & kv : map_) {
            ::close(kv.second);
        }
    }

    int get(const std::string & path) {
        auto it = map_.find(path);
        if (it != map_.end()) {
            lru_.remove(path);
            lru_.push_front(path);
            return it->second;
        }
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("Failed to open safetensors shard '" + path + "': " + std::strerror(errno));
        }
        if (map_.size() >= kMaxOpenFds) {
            const std::string victim = lru_.back();
            lru_.pop_back();
            ::close(map_[victim]);
            map_.erase(victim);
        }
        map_[path] = fd;
        lru_.push_front(path);
        return fd;
    }

private:
    std::unordered_map<std::string, int> map_;
    std::list<std::string> lru_;
};

static void pread_exact_dontneed(int fd, size_t offset, size_t size, uint8_t * dst) {
    size_t done = 0;
    while (done < size) {
        const size_t chunk = std::min(kChunkReadBytes, size - done);
        size_t chunk_done = 0;
        while (chunk_done < chunk) {
            ssize_t r = ::pread(fd, dst + done + chunk_done, chunk - chunk_done, static_cast<off_t>(offset + done + chunk_done));
            if (r <= 0) {
                if (r < 0 && errno == EINTR) continue;
                throw std::runtime_error("pread failed at offset " + std::to_string(offset + done + chunk_done));
            }
            chunk_done += static_cast<size_t>(r);
        }
        ::posix_fadvise(fd, static_cast<off_t>(offset + done), static_cast<off_t>(chunk), POSIX_FADV_DONTNEED);
        done += chunk;
    }
}

class OutputCacheEvictor {
public:
    explicit OutputCacheEvictor(std::string output_path) : output_path_(std::move(output_path)) {}

    ~OutputCacheEvictor() {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    // Periodically initiate async writeback on completed 64 MiB chunks and evict the prior
    // flushed chunk so page cache stays bounded without stalling the reader thread (§4.2).
    void poll_and_evict_chunks() {
        if (output_path_.empty()) {
            return;
        }
        if (fd_ < 0) {
            fd_ = ::open(output_path_.c_str(), O_RDONLY);
            if (fd_ < 0) {
                return;
            }
        }
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size <= 0) {
            return;
        }
        const size_t file_size = static_cast<size_t>(st.st_size);
        while (file_size >= next_writeback_offset_ + kChunkWriteBytes) {
            if (has_pending_evict_) {
                wait_and_evict_range(pending_evict_offset_, pending_evict_len_);
                has_pending_evict_ = false;
            }
            start_writeback_range(next_writeback_offset_, kChunkWriteBytes);
            pending_evict_offset_ = next_writeback_offset_;
            pending_evict_len_ = kChunkWriteBytes;
            has_pending_evict_ = true;
            next_writeback_offset_ += kChunkWriteBytes;
        }
    }

    void flush_and_evict_remaining() {
        if (output_path_.empty()) {
            return;
        }
        if (fd_ < 0) {
            fd_ = ::open(output_path_.c_str(), O_RDONLY);
            if (fd_ < 0) {
                return;
            }
        }
        if (has_pending_evict_) {
            wait_and_evict_range(pending_evict_offset_, pending_evict_len_);
            has_pending_evict_ = false;
        }
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size <= 0) {
            return;
        }
        const size_t file_size = static_cast<size_t>(st.st_size);
        while (next_writeback_offset_ < file_size) {
            const size_t chunk = std::min(kChunkWriteBytes, file_size - next_writeback_offset_);
            start_writeback_range(next_writeback_offset_, chunk);
            wait_and_evict_range(next_writeback_offset_, chunk);
            next_writeback_offset_ += chunk;
        }
    }

private:
    void start_writeback_range(size_t offset, size_t len) const {
        if (fd_ < 0 || len == 0) {
            return;
        }
#ifdef __linux__
        ::sync_file_range(
            fd_,
            static_cast<off_t>(offset),
            static_cast<off_t>(len),
            SYNC_FILE_RANGE_WRITE
        );
#endif
    }

    void wait_and_evict_range(size_t offset, size_t len) const {
        if (fd_ < 0 || len == 0) {
            return;
        }
#ifdef __linux__
        ::sync_file_range(
            fd_,
            static_cast<off_t>(offset),
            static_cast<off_t>(len),
            SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER
        );
#endif
        ::posix_fadvise(fd_, static_cast<off_t>(offset), static_cast<off_t>(len), POSIX_FADV_DONTNEED);
    }

    std::string output_path_;
    int fd_ = -1;
    size_t next_writeback_offset_ = 0;
    size_t pending_evict_offset_ = 0;
    size_t pending_evict_len_ = 0;
    bool has_pending_evict_ = false;
};

class StreamReader {
public:
    explicit StreamReader(const std::string & manifest_path, const std::string & output_path = "")
        : out_evictor_(output_path) {
        std::ifstream f(manifest_path);
        if (!f) {
            throw std::runtime_error("Failed to open manifest: " + manifest_path);
        }
        nlohmann::json j = nlohmann::json::parse(f);
        for (const auto & item : j.at("tensors")) {
            TensorSource ts;
            const std::string name = item.at("gguf_name").get<std::string>();
            ts.kind = item.at("kind").get<std::string>();
            if (ts.kind == "inline_b64") {
                ts.inline_bytes = decode_b64(item.at("data_b64").get<std::string>());
            } else if (ts.kind == "safetensors") {
                ts.shard = item.at("shard").get<std::string>();
                ts.data_offset = item.at("data_offset").get<size_t>();
                ts.byte_length = item.at("byte_length").get<size_t>();
                ts.src_dtype = item.at("src_dtype").get<std::string>();
                ts.dst_dtype = item.at("dst_dtype").get<std::string>();
                ts.shape = item.at("shape").get<std::vector<int64_t>>();
                ts.transform = item.value("transform", std::string("none"));
                ts.n_head = item.value("n_head", int64_t(0));
            } else {
                throw std::runtime_error("Unknown manifest tensor kind: " + ts.kind);
            }
            sources_.emplace(name, std::move(ts));
        }
    }

    bool read_range(const char * tensor_name, size_t offs, size_t size, void * dst_buf) {
        out_evictor_.poll_and_evict_chunks();
        auto it = sources_.find(tensor_name);
        if (it == sources_.end()) {
            std::fprintf(stderr, "quantlab-gguf-streamer: tensor '%s' missing from manifest\n", tensor_name);
            return false;
        }
        const TensorSource & ts = it->second;
        uint8_t * dst = static_cast<uint8_t *>(dst_buf);

        if (ts.kind == "inline_b64") {
            if (offs > ts.inline_bytes.size() || size > ts.inline_bytes.size() - offs) {
                std::fprintf(stderr, "quantlab-gguf-streamer: inline bounds exceeded for '%s'\n", tensor_name);
                return false;
            }
            std::memcpy(dst, ts.inline_bytes.data() + offs, size);
            return true;
        }

        const int fd = fds_.get(ts.shard);
        const size_t src_elem = dtype_elem_bytes(ts.src_dtype);
        const size_t dst_elem = dtype_elem_bytes(ts.dst_dtype);

        if (ts.transform == "none") {
            if (ts.src_dtype == ts.dst_dtype) {
                if (offs > ts.byte_length || size > ts.byte_length - offs) {
                    throw std::runtime_error("Safetensors read out of bounds for " + std::string(tensor_name));
                }
                if (ts.data_offset > static_cast<size_t>(std::numeric_limits<off_t>::max()) - offs - size) {
                    throw std::runtime_error("File offset overflow for " + std::string(tensor_name));
                }
                pread_exact_dontneed(fd, ts.data_offset + offs, size, dst);
                return true;
            }
            if (offs % dst_elem != 0 || size % dst_elem != 0) {
                throw std::runtime_error("Unaligned converted tensor read for " + std::string(tensor_name));
            }
            const size_t start_elem = offs / dst_elem;
            const size_t n_elems = size / dst_elem;
            const size_t total_src_elems = ts.byte_length / src_elem;
            if (start_elem > total_src_elems || n_elems > total_src_elems - start_elem) {
                throw std::runtime_error("Converted tensor read out of bounds for " + std::string(tensor_name));
            }
            if (n_elems > std::numeric_limits<size_t>::max() / src_elem) {
                throw std::runtime_error("Converted tensor size overflow for " + std::string(tensor_name));
            }
            const size_t src_offs = start_elem * src_elem;
            const size_t src_bytes = n_elems * src_elem;
            if (ts.data_offset > static_cast<size_t>(std::numeric_limits<off_t>::max()) - src_offs - src_bytes) {
                throw std::runtime_error("Converted file offset overflow for " + std::string(tensor_name));
            }
            if (scratch_.size() < src_bytes) {
                scratch_.resize(src_bytes);
            }
            pread_exact_dontneed(fd, ts.data_offset + src_offs, src_bytes, scratch_.data());
            convert_dtype_buffer(ts.src_dtype, ts.dst_dtype, scratch_.data(), dst, n_elems);
            return true;
        }

        if (ts.transform == "rope_qk") {
            if (ts.shape.empty() || ts.n_head <= 0) {
                throw std::runtime_error("Invalid rope_qk metadata for " + std::string(tensor_name));
            }
            const int64_t total_rows = ts.shape[0];
            if (total_rows <= 0 || total_rows % ts.n_head != 0) {
                throw std::runtime_error("Invalid rope_qk row/head geometry for " + std::string(tensor_name));
            }
            int64_t cols = 1;
            for (size_t d = 1; d < ts.shape.size(); ++d) {
                if (ts.shape[d] <= 0 || cols > std::numeric_limits<int64_t>::max() / ts.shape[d]) {
                    throw std::runtime_error("Invalid rope_qk shape dim for " + std::string(tensor_name));
                }
                cols *= ts.shape[d];
            }
            const int64_t d_head = total_rows / ts.n_head;
            if (d_head <= 0 || d_head % 2 != 0) {
                throw std::runtime_error("Invalid rope_qk d_head (must be positive even) for " + std::string(tensor_name));
            }
            if (static_cast<size_t>(cols) > std::numeric_limits<size_t>::max() / std::max(src_elem, dst_elem)) {
                throw std::runtime_error("rope_qk row byte overflow for " + std::string(tensor_name));
            }
            const size_t src_row_bytes = static_cast<size_t>(cols) * src_elem;
            const size_t dst_row_bytes = static_cast<size_t>(cols) * dst_elem;
            if (offs % dst_row_bytes != 0 || size % dst_row_bytes != 0) {
                throw std::runtime_error("Unaligned rope_qk read for " + std::string(tensor_name));
            }
            const int64_t start_row = static_cast<int64_t>(offs / dst_row_bytes);
            const int64_t nrows = static_cast<int64_t>(size / dst_row_bytes);
            if (start_row < 0 || nrows < 0 || start_row > total_rows || nrows > total_rows - start_row) {
                throw std::runtime_error("rope_qk read out of row bounds for " + std::string(tensor_name));
            }
            if (static_cast<size_t>(d_head) > std::numeric_limits<size_t>::max() / src_row_bytes) {
                throw std::runtime_error("rope_qk head byte overflow for " + std::string(tensor_name));
            }
            const size_t head_src_bytes = static_cast<size_t>(d_head) * src_row_bytes;
            if (scratch_.size() < head_src_bytes) {
                scratch_.resize(head_src_bytes);
            }

            int64_t cur_cached_head = -1;
            for (int64_t out_r = start_row; out_r < start_row + nrows; ++out_r) {
                const int64_t h = out_r / d_head;
                const int64_t rem = out_r % d_head;
                const int64_t p = rem / 2;
                const int64_t q = rem % 2;
                const int64_t local_in_r = q * (d_head / 2) + p;
                if (h != cur_cached_head) {
                    const size_t head_off = static_cast<size_t>(h) * head_src_bytes;
                    if (head_off > ts.byte_length || head_src_bytes > ts.byte_length - head_off) {
                        throw std::runtime_error("rope_qk head offset out of bounds for " + std::string(tensor_name));
                    }
                    pread_exact_dontneed(
                        fd,
                        ts.data_offset + head_off,
                        head_src_bytes,
                        scratch_.data()
                    );
                    cur_cached_head = h;
                }
                const uint8_t * row_src = scratch_.data() + static_cast<size_t>(local_in_r) * src_row_bytes;
                uint8_t * row_dst = dst + static_cast<size_t>(out_r - start_row) * dst_row_bytes;
                convert_dtype_buffer(ts.src_dtype, ts.dst_dtype, row_src, row_dst, static_cast<size_t>(cols));
            }
            return true;
        }

        throw std::runtime_error("Unsupported transform '" + ts.transform + "' for " + std::string(tensor_name));
    }

    void finalize_output_eviction() {
        out_evictor_.flush_and_evict_remaining();
    }

private:
    std::unordered_map<std::string, TensorSource> sources_;
    FdCache fds_;
    std::vector<uint8_t> scratch_;
    OutputCacheEvictor out_evictor_;
};

static bool stream_read_cb(
        const char * tensor_name,
        size_t offset_bytes,
        size_t size_bytes,
        void * dst_buf,
        void * user_data) {
    try {
        return static_cast<StreamReader *>(user_data)->read_range(tensor_name, offset_bytes, size_bytes, dst_buf);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "quantlab-gguf-streamer: %s\n", e.what());
        return false;
    }
}

static void print_usage(const char * prog) {
    std::fprintf(stderr,
        "Usage: %s --header <header.gguf> --manifest <manifest.json> --output <out.gguf> --ftype <FTYPE> [options]\n"
        "Options:\n"
        "  --imatrix <path>\n"
        "  --tensor-type <name=type>   (repeatable)\n"
        "  --output-tensor-type <type>\n"
        "  --token-embedding-type <type>\n"
        "  --threads <N>\n"
        "  --max-buffer-size <MiB>\n"
        "  --allow-sub4-test-only\n",
        prog);
}

}  // namespace

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    std::string header_path;
    std::string manifest_path;
    std::string output_path;
    std::string ftype_name;
    std::string imatrix_path;
    std::vector<std::pair<std::string, ggml_type>> tt_overrides;
    ggml_type output_tensor_type = GGML_TYPE_COUNT;
    ggml_type token_embedding_type = GGML_TYPE_COUNT;
    int threads = 0;
    size_t max_buf_mib = 0;
    bool allow_sub4_test_only = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char * flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("Missing argument for ") + flag);
            }
            return argv[++i];
        };

        try {
            if (arg == "--header") {
                header_path = need_val("--header");
            } else if (arg == "--manifest") {
                manifest_path = need_val("--manifest");
            } else if (arg == "--output") {
                output_path = need_val("--output");
            } else if (arg == "--ftype") {
                ftype_name = need_val("--ftype");
            } else if (arg == "--imatrix") {
                imatrix_path = need_val("--imatrix");
            } else if (arg == "--output-tensor-type") {
                const std::string val = need_val("--output-tensor-type");
                output_tensor_type = parse_ggml_type_name(val);
                if (output_tensor_type == GGML_TYPE_COUNT) {
                    throw std::runtime_error("Invalid --output-tensor-type: " + val);
                }
            } else if (arg == "--token-embedding-type") {
                const std::string val = need_val("--token-embedding-type");
                token_embedding_type = parse_ggml_type_name(val);
                if (token_embedding_type == GGML_TYPE_COUNT) {
                    throw std::runtime_error("Invalid --token-embedding-type: " + val);
                }
            } else if (arg == "--tensor-type") {
                const std::string val = need_val("--tensor-type");
                const size_t eq = val.find('=');
                if (eq == std::string::npos || eq == 0 || eq + 1 >= val.size()) {
                    throw std::runtime_error("Invalid --tensor-type (expected name=type): " + val);
                }
                std::string name = val.substr(0, eq);
                for (char & c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                ggml_type gt = parse_ggml_type_name(val.substr(eq + 1));
                if (gt == GGML_TYPE_COUNT) {
                    throw std::runtime_error("Invalid ggml_type in --tensor-type: " + val);
                }
                tt_overrides.emplace_back(std::move(name), gt);
            } else if (arg == "--threads") {
                threads = std::stoi(need_val("--threads"));
                if (threads < 0) {
                    throw std::runtime_error("--threads must be non-negative");
                }
            } else if (arg == "--max-buffer-size") {
                max_buf_mib = std::stoull(need_val("--max-buffer-size"));
                if (max_buf_mib > 65536ull) {
                    throw std::runtime_error("--max-buffer-size exceeds 65536 MiB cap");
                }
            } else if (arg == "--allow-sub4-test-only") {
                allow_sub4_test_only = true;
            } else {
                print_usage(argv[0]);
                return 2;
            }
        } catch (const std::exception & e) {
            std::fprintf(stderr, "quantlab-gguf-streamer: %s\n", e.what());
            return 2;
        }
    }

    if (header_path.empty() || manifest_path.empty() || output_path.empty() || ftype_name.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    const std::string upper_ftype = to_upper(ftype_name);
    const FtypeOption * selected_opt = nullptr;
    for (const auto & opt : kFtypeOptions) {
        if (upper_ftype == opt.name) {
            selected_opt = &opt;
            break;
        }
    }
    if (!selected_opt) {
        std::fprintf(stderr, "quantlab-gguf-streamer: unsupported ftype '%s'\n", ftype_name.c_str());
        return 2;
    }

    // Hard >= 4-bit precision floor check (architecture_v2.md Invariant 1)
    if (!allow_sub4_test_only) {
        if (!selected_opt->allowed_prod) {
            std::fprintf(stderr, "Precision floor violated: ftype '%s' is sub-4-bit and forbidden in production\n", ftype_name.c_str());
            return 3;
        }
        if (output_tensor_type != GGML_TYPE_COUNT && is_sub4_ggml_type(output_tensor_type)) {
            std::fprintf(stderr, "Precision floor violated: output-tensor-type '%s' is sub-4-bit\n", ggml_type_name(output_tensor_type));
            return 3;
        }
        if (token_embedding_type != GGML_TYPE_COUNT && is_sub4_ggml_type(token_embedding_type)) {
            std::fprintf(stderr, "Precision floor violated: token-embedding-type '%s' is sub-4-bit\n", ggml_type_name(token_embedding_type));
            return 3;
        }
        for (const auto & tt : tt_overrides) {
            if (is_sub4_ggml_type(tt.second)) {
                std::fprintf(stderr, "Precision floor violated: tensor-type '%s=%s' is sub-4-bit\n", tt.first.c_str(), ggml_type_name(tt.second));
                return 3;
            }
        }
    }

    llama_model_quantize_params params = llama_model_quantize_default_params();
    params.ftype = selected_opt->ftype;
    params.nthread = threads;
    params.output_tensor_type = output_tensor_type;
    params.token_embedding_type = token_embedding_type;
    if (max_buf_mib > 0) {
        params.max_buf_size = max_buf_mib * 1024ull * 1024ull;
    }

    std::vector<llama_model_tensor_override> tto;
    if (!tt_overrides.empty()) {
        tto.reserve(tt_overrides.size() + 1);
        for (const auto & tt : tt_overrides) {
            tto.push_back({ tt.first.c_str(), tt.second });
        }
        tto.push_back({ nullptr, GGML_TYPE_COUNT });
        params.tt_overrides = tto.data();
    }

    std::vector<std::string> imatrix_datasets;
    std::unordered_map<std::string, std::vector<float>> values_data;
    std::unordered_map<std::string, std::vector<float>> activations_data;
    std::unordered_map<std::string, std::vector<float>> statistics_data;
    std::vector<std::string> stats_schema;
    std::vector<llama_model_imatrix_data> vdata;
    std::vector<llama_model_imatrix_data> adata;
    std::vector<llama_model_imatrix_data> sdata;
    std::vector<const char *> sschema;
    std::vector<llama_model_kv_override> kv_overrides;

    if (!imatrix_path.empty()) {
        common_imatrix loaded;
        if (!common_imatrix_load(imatrix_path, loaded)) {
            std::fprintf(stderr, "quantlab-gguf-streamer: failed to load imatrix '%s'\n", imatrix_path.c_str());
            return 1;
        }
        for (const auto & [name, entry] : loaded.entries) {
            const int64_t ncounts = static_cast<int64_t>(entry.counts.size());
            const int64_t nsums = static_cast<int64_t>(entry.sums.size());
            if (ncounts == 0 || nsums == 0) continue;
            const int64_t ne0 = nsums / ncounts;
            auto & values = values_data[name];
            values.resize(static_cast<size_t>(nsums));
            if (!loaded.is_legacy) {
                for (int64_t j = 0; j < ncounts; ++j) {
                    const float count = static_cast<float>(entry.counts[j]);
                    for (int64_t i = 0; i < ne0; ++i) {
                        values[static_cast<size_t>(j * ne0 + i)] = count > 0.0f
                            ? entry.sums[static_cast<size_t>(j * ne0 + i)] / count
                            : 1.0f;
                    }
                }
            } else {
                const int64_t ncall = entry.counts[0];
                for (int64_t i = 0; i < nsums; ++i) {
                    values[static_cast<size_t>(i)] = ncall > 0 ? entry.sums[static_cast<size_t>(i)] / ncall : entry.sums[static_cast<size_t>(i)];
                }
            }
            if (!entry.activations.empty()) {
                auto & activations = activations_data[name];
                activations.resize(entry.activations.size());
                if (!loaded.is_legacy) {
                    for (int64_t j = 0; j < ncounts; ++j) {
                        const float count = static_cast<float>(entry.counts[j]);
                        for (int64_t i = 0; i < ne0; ++i) {
                            activations[static_cast<size_t>(j * ne0 + i)] = count > 0.0f
                                ? entry.activations[static_cast<size_t>(j * ne0 + i)] / count
                                : 0.0f;
                        }
                    }
                } else {
                    const int64_t ncall = entry.counts[0];
                    for (size_t i = 0; i < entry.activations.size(); ++i) {
                        activations[i] = ncall > 0 ? entry.activations[i] / ncall : entry.activations[i];
                    }
                }
            }
            if (!entry.stats.empty()) {
                statistics_data[name] = entry.stats;
            }
        }
        imatrix_datasets = std::move(loaded.datasets);
        stats_schema = std::move(loaded.stats_schema);
        int m_last = loaded.chunk_count;
        if (!values_data.empty()) {
            vdata.reserve(values_data.size() + 1);
            for (const auto & kv : values_data) {
                vdata.push_back({ kv.first.c_str(), kv.second.data(), kv.second.size() });
            }
            vdata.push_back({ nullptr, nullptr, 0 });
            params.imatrix = vdata.data();

            llama_model_kv_override kvo_cnt{};
            std::snprintf(kvo_cnt.key, sizeof(kvo_cnt.key), "quantize.imatrix.entries_count");
            kvo_cnt.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
            kvo_cnt.val_i64 = static_cast<int64_t>(values_data.size());
            kv_overrides.push_back(kvo_cnt);

            if (m_last > 0) {
                llama_model_kv_override kvo_chk{};
                std::snprintf(kvo_chk.key, sizeof(kvo_chk.key), "quantize.imatrix.chunks_count");
                kvo_chk.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
                kvo_chk.val_i64 = m_last;
                kv_overrides.push_back(kvo_chk);
            }
            kv_overrides.emplace_back();
            kv_overrides.back().key[0] = 0;
            params.kv_overrides = kv_overrides.data();
        }
        if (!activations_data.empty()) {
            adata.reserve(activations_data.size() + 1);
            for (const auto & kv : activations_data) {
                adata.push_back({ kv.first.c_str(), kv.second.data(), kv.second.size() });
            }
            adata.push_back({ nullptr, nullptr, 0 });
            params.activations = adata.data();
        }
        if (!statistics_data.empty()) {
            sdata.reserve(statistics_data.size() + 1);
            for (const auto & kv : statistics_data) {
                sdata.push_back({ kv.first.c_str(), kv.second.data(), kv.second.size() });
            }
            sdata.push_back({ nullptr, nullptr, 0 });
            params.statistics = sdata.data();
            sschema.reserve(stats_schema.size() + 1);
            for (const auto & s : stats_schema) sschema.push_back(s.c_str());
            sschema.push_back(nullptr);
            params.stats_schema = sschema.data();
        }
    }

    try {
        StreamReader reader(manifest_path, output_path);
        llama_backend_init();
        uint32_t rc = llama_model_quantize_stream(
            header_path.c_str(),
            output_path.c_str(),
            &params,
            stream_read_cb,
            &reader
        );
        llama_backend_free();
        if (rc != 0) {
            return static_cast<int>(rc);
        }
        reader.finalize_output_eviction();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "quantlab-gguf-streamer: fatal: %s\n", e.what());
        return 1;
    }

    return 0;
}
