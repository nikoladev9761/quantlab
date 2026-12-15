# QuantLab v2.5 Public Worker Image (C4: architecture_v2.md §1.1, §8)
# Stage 1: Build pinned llama.cpp + libggml.so + quantlab-gguf-streamer for CUDA 80;86;89;90;120
FROM nvidia/cuda:13.0.2-devel-ubuntu24.04 AS llama-builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    cmake \
    ninja-build \
    g++ \
    pkg-config \
    python3 \
    && rm -rf /var/lib/apt/lists/*

COPY docker/llama.cpp.version /tmp/llama.cpp.version
COPY docker/gguf_streamer /tmp/gguf_streamer

RUN set -eux; \
    . /tmp/llama.cpp.version; \
    mkdir -p /src/llama.cpp; \
    curl -fsSL "https://github.com/ggml-org/llama.cpp/archive/${LLAMA_CPP_COMMIT}.tar.gz" \
        | tar -xz --strip-components=1 -C /src/llama.cpp; \
    cp /tmp/gguf_streamer/quantlab_gguf_streamer.cpp /src/llama.cpp/tools/quantize/quantlab_gguf_streamer.cpp; \
    python3 /tmp/gguf_streamer/apply_llama_patch.py /src/llama.cpp

WORKDIR /src/llama.cpp
RUN ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1 \
    && cmake -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=OFF \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="80;86;89;90;120" \
    -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_CURL=OFF \
    -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,/usr/local/cuda/lib64/stubs" \
    -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-rpath-link,/usr/local/cuda/lib64/stubs" \
    && LD_LIBRARY_PATH="/usr/local/cuda/lib64/stubs:${LD_LIBRARY_PATH:-}" \
       cmake --build build --parallel "$(nproc)" --target \
        llama-quantize \
        llama-perplexity \
        llama-bench \
        llama-tokenize \
        quantlab-gguf-streamer

RUN set -eux; \
    mkdir -p /opt/llama.cpp/bin /opt/llama.cpp/lib; \
    for b in llama-quantize llama-perplexity llama-bench llama-tokenize quantlab-gguf-streamer; do \
        cp -L "build/bin/${b}" /opt/llama.cpp/bin/; \
    done; \
    cp -a build/bin/*.so* /opt/llama.cpp/lib/; \
    cp convert_hf_to_gguf.py /opt/llama.cpp/; \
    cp -r conversion /opt/llama.cpp/; \
    cp -r gguf-py /opt/llama.cpp/


# Stage 2: Minimal CUDA 13.0 runtime + Python 3.12 + PyTorch cu130 + QuantLab Engine
FROM nvidia/cuda:13.0.2-runtime-ubuntu24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    tini \
    zstd \
    ca-certificates \
    libgomp1 \
    git \
    gcc \
    libc6-dev \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /uvx /usr/local/bin/

ENV UV_PYTHON_INSTALL_DIR=/opt/python
RUN uv python install 3.12 && uv venv --python 3.12 /opt/venv

# Install CUDA 13.0 PyTorch (sm_120 Blackwell) first and pin exact version
RUN uv pip install --python /opt/venv/bin/python \
    --index-url https://download.pytorch.org/whl/cu130 \
    torch \
    && /opt/venv/bin/python -c "import torch; print('torch:', torch.__version__, 'archs:', torch.cuda.get_arch_list())"

# Copy compiled llama.cpp before workspace code so Python edits keep C++/torch layers cached
COPY --from=llama-builder /opt/llama.cpp /opt/llama.cpp
RUN echo "/opt/llama.cpp/lib" > /etc/ld.so.conf.d/quantlab.conf && ldconfig

COPY pyproject.toml /opt/quantlab/pyproject.toml
COPY packages/quantlab-core /opt/quantlab/packages/quantlab-core
COPY packages/quantlab-engine /opt/quantlab/packages/quantlab-engine
COPY tests /opt/quantlab/tests

RUN set -eux; \
    TORCH_VER=$(/opt/venv/bin/python -c "import torch; print(torch.__version__)"); \
    echo "torch==${TORCH_VER}" > /tmp/torch-pin.txt; \
    uv pip install --python /opt/venv/bin/python \
        --extra-index-url https://download.pytorch.org/whl/cu130 \
        --index-strategy unsafe-best-match \
        --constraint /tmp/torch-pin.txt \
        --editable /opt/quantlab/packages/quantlab-core \
        --editable "/opt/quantlab/packages/quantlab-engine[worker]" \
        pytest; \
    rm -f /tmp/torch-pin.txt

# Reuse Ubuntu 24.04 UID/GID 1000 cleanly as 'quantlab'
RUN set -eux; \
    if id -u ubuntu >/dev/null 2>&1; then \
        usermod -l quantlab -d /home/quantlab -m ubuntu; \
        groupmod -n quantlab ubuntu; \
    else \
        groupadd -g 1000 quantlab && useradd -m -u 1000 -g 1000 -s /bin/bash quantlab; \
    fi; \
    mkdir -p /data /export /tmp/quantlab /home/quantlab/.cache; \
    chown -R 1000:1000 /data /export /tmp/quantlab /home/quantlab /opt/quantlab

ENV PATH="/opt/venv/bin:/opt/llama.cpp/bin:${PATH}" \
    HF_HOME="/data/hf-cache" \
    QUANTLAB_LLAMA_DIR="/opt/llama.cpp" \
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
    PYTHONUNBUFFERED=1

USER 1000:1000
WORKDIR /opt/quantlab

ENTRYPOINT ["/usr/bin/tini", "--", "quantlab"]
CMD ["--help"]
