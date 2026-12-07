"""Shared precision policy for standalone and distributed MACE parity probes."""

from __future__ import annotations

import os
import torch


def configure_precision(policy: str) -> dict[str, object]:
    if policy != "no_tf32":
        raise ValueError(f"Unsupported MACE precision policy: {policy}")
    if os.environ.get("NVIDIA_TF32_OVERRIDE") != "0":
        raise RuntimeError("Set NVIDIA_TF32_OVERRIDE=0 before starting PyTorch")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return {
        "policy": policy,
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE"),
    }
