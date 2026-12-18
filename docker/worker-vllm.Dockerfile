# Container C4b: Optional vLLM runtime verification sidecar layered cleanly over C4a worker image (§1.1).
ARG WORKER_BASE_IMAGE=quantlab-worker:latest
FROM ${WORKER_BASE_IMAGE}

USER root

ENV QUANTLAB_VLLM_PYTHON=/opt/venv-vllm/bin/python

# Install vLLM + compatible compressed-tensors inside isolated /opt/venv-vllm (§1.1)
# Keep /opt/vllm-venv symlink for backwards compatibility with legacy callers.
RUN uv venv --python 3.12 /opt/venv-vllm \
 && uv pip install --python /opt/venv-vllm/bin/python \
      --extra-index-url https://download.pytorch.org/whl/cu130 \
      --index-strategy unsafe-best-match \
      "vllm==0.34.0" \
 && ln -sfn /opt/venv-vllm /opt/vllm-venv \
 && chown -R 1000:1000 /opt/venv-vllm

USER 1000:1000

RUN /opt/venv-vllm/bin/python -c "import torch, vllm, compressed_tensors; print('vllm sidecar ready:', vllm.__version__, 'ct:', compressed_tensors.__version__, 'torch:', torch.__version__)"
