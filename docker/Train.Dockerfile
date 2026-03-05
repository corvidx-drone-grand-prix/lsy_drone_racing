# G&CNet GPU Training Image
# Base: CUDA 12.3 + cuDNN 9 on Ubuntu 22.04
# Compatible with RTX 3050 (driver 581.83, CUDA 13.0 — backward-compatible with 12.x libs)
#
# Build context: v1/  (parent of lsy_drone_racing/)
# Usage:
#   docker compose --profile train up --build
#
# To run interactively:
#   docker compose run --rm train bash

FROM nvidia/cuda:12.3.2-cudnn9-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

# ── System deps ──────────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-dev \
    python3.11-venv \
    python3-pip \
    git \
    curl \
    build-essential \
    libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*

# Make python3.11 the default
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1 \
    && python -m pip install --upgrade pip

WORKDIR /workspace

# ── Install lsy_drone_racing [sim + gpu] ─────────────────────────────────────
# Two-step: deps first (cached layer), then source (invalidated on code change)
COPY lsy_drone_racing/pyproject.toml lsy_drone_racing/pyproject.toml
# Install all listed deps from PyPI (local path deps like acados skipped at this stage)
RUN pip install --no-cache-dir \
    "gymnasium[array-api]>=1.2.0" \
    "ml-collections>=1.0" \
    "packaging>=24.0" \
    "warp-lang" \
    "fire>=0.6.0" \
    "numpy" \
    "toml>=0.10.2"
COPY lsy_drone_racing ./lsy_drone_racing
RUN pip install --no-cache-dir -e "./lsy_drone_racing[sim,gpu]"

# ── Install monorace ─────────────────────────────────────────────────────────
# Install base deps first (without lsy extra to avoid local path resolution)
COPY monorace/pyproject.toml monorace/pyproject.toml
RUN pip install --no-cache-dir \
    "gymnasium>=1.0.0" \
    "stable-baselines3>=2.3.0" \
    "torch>=2.2.0" \
    "scipy>=1.11.0" \
    "tensorboard>=2.15.0" \
    "wandb>=0.18.0" \
    "pyyaml>=6.0" \
    "tqdm>=4.65.0" \
    "rich>=13.0.0"
COPY monorace ./monorace
# Install monorace without [lsy] extra — lsy_drone_racing already installed above
RUN pip install --no-cache-dir -e "./monorace"

# ── Required by crazyflow (must be set before scipy is imported) ──────────────
ENV SCIPY_ARRAY_API=1

# ── JAX GPU configuration ─────────────────────────────────────────────────────
# Disable memory preallocation so JAX shares GPU with PyTorch (SB3 policy)
ENV XLA_PYTHON_CLIENT_PREALLOCATE=false
ENV XLA_PYTHON_CLIENT_MEM_FRACTION=0.5
ENV JAX_PLATFORM_NAME=gpu

# GPU visibility is verified at runtime (build has no GPU access)
# To check: docker compose run --rm train python -c "import jax; print(jax.devices())"

# ── Entrypoint ────────────────────────────────────────────────────────────────
WORKDIR /workspace/monorace
CMD ["python", "-m", "monorace.training.train_gcnet", "--config", "configs/train_v13.yaml", "--no_wandb"]
