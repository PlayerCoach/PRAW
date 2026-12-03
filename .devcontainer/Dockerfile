FROM mcr.microsoft.com/devcontainers/base:ubuntu-24.04

RUN mkdir -p /home/vscode/.claude && chown vscode:vscode /home/vscode/.claude

# CUDA (sam kompilator + runtime). Sterownik przychodzi z Windowsa przez --gpus=all.
# RTX 5080 (Blackwell, sm_120) wymaga CUDA >= 12.8.
RUN apt-get update && apt-get install -y --no-install-recommends wget ca-certificates \
 && wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb \
 && dpkg -i cuda-keyring_1.1-1_all.deb && rm cuda-keyring_1.1-1_all.deb \
 && apt-get update \
 && apt-get install -y --no-install-recommends cuda-nvcc-12-8 cuda-cudart-dev-12-8 \
 && rm -rf /var/lib/apt/lists/*

ENV PATH=/usr/local/cuda/bin:${PATH}