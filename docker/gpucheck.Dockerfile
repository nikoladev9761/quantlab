# Minimal CUDA 13.0 GPU verification image (architecture_v2.md §8)
FROM nvidia/cuda:13.0.2-base-ubuntu24.04

ENTRYPOINT ["nvidia-smi"]
