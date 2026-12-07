#!/usr/bin/env python3
"""Report whether an NVIDIA development image can host the MACE E2E build."""
import json
import platform
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version


def installed(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def main():
    import torch

    nvcc = shutil.which("nvcc")
    nvcc_version = None
    if nvcc:
        nvcc_version = subprocess.run(
            [nvcc, "--version"], capture_output=True, text=True, check=True
        ).stdout.strip().splitlines()[-1]
    report = {
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "nvcc": nvcc,
        "nvcc_version": nvcc_version,
        "mace_torch": installed("mace-torch"),
        "cuequivariance": installed("cuequivariance"),
        "cuequivariance_torch": installed("cuequivariance-torch"),
        "cuequivariance_ops_cu13": installed("cuequivariance-ops-cu13"),
        "cuequivariance_ops_torch_cu13": installed("cuequivariance-ops-torch-cu13"),
    }
    report["base_build_ready"] = (
        report["architecture"] == "aarch64"
        and sys.version_info >= (3, 12)
        and bool(nvcc)
        and bool(report["torch_cuda"])
        and report["torch_cuda"].startswith("13.")
        and report["cuda_available"]
    )
    report["campaign_torch_exact"] = (
        report["torch"].split("+")[0] == "2.13.0"
        and report["torch_cuda"] == "13.0"
    )
    print(json.dumps(report, indent=2), flush=True)
    if not report["base_build_ready"]:
        raise SystemExit("Image lacks a required ARM64/CUDA build component")
    if not report["campaign_torch_exact"]:
        print("Image toolchain is usable, but campaign Torch 2.13.0/cu130 needs a separate venv.")
    else:
        print("Image Torch matches the campaign pin; CuEq imports still require installation/probing.")


if __name__ == "__main__":
    main()
