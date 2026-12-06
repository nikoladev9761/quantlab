# syntax=docker/dockerfile:1.7
# Container C4b: Optional vLLM runtime verification sidecar layered cleanly over C4a worker image.
ARG WORKER_BASE_IMAGE=quantlab-worker:latest
FROM ${WORKER_BASE_IMAGE}

USER root

ENV QUANTLAB_VLLM_PYTHON=/opt/vllm-venv/bin/python

# Install vLLM + compatible compressed-tensors inside an isolated venv so base QuantLab worker packages stay untouched
RUN uv venv --python 3.12 /opt/vllm-venv \
 && uv pip install --python /opt/vllm-venv/bin/python \
      --extra-index-url https://download.pytorch.org/whl/cu130 \
      --index-strategy unsafe-best-match \
      "vllm==0.34.0" \
 && chown -R 1000:1000 /opt/vllm-venv

USER 1000:1000

RUN /opt/vllm-venv/bin/python -c "import torch, vllm, compressed_tensors; print('vllm sidecar ready:', vllm.__version__, 'ct:', compressed_tensors.__version__, 'torch:', torch.__version__)"
