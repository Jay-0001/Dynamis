#!/usr/bin/env bash
# Build a fresh MACE CuEq environment inside an Empire Beta allocation.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_mace_lib.sh"
test -n "${SLURM_JOB_ID:-}" || {
    echo "Refusing to build on a login node. Submit scripts/build_mace_env.sbatch." >&2
    exit 1
}
test -s "$MACE_OFF24_FILE" || { echo "OFF24 checkpoint missing: $MACE_OFF24_FILE" >&2; exit 1; }
test -s "$MACE_MPA_FILE" || { echo "MPA checkpoint missing: $MACE_MPA_FILE" >&2; exit 1; }
exp2_export_cuda
if ! command -v "$EXP2_UV" >/dev/null 2>&1; then
    echo "uv not found: EXP2_UV=$EXP2_UV" >&2
    echo "HOME=$HOME PATH=$PATH" >&2
    echo "Install uv in a location visible on compute nodes, or set EXP2_UV to its absolute path in cluster.local.env." >&2
    exit 1
fi
echo "Using uv: $(command -v "$EXP2_UV")"
test -x "$EXP2_CUDA_HOME/bin/nvcc" || { echo "CUDA toolkit missing: $EXP2_CUDA_HOME" >&2; exit 1; }
echo "CUDA toolkit: $EXP2_CUDA_HOME ($("$EXP2_CUDA_HOME/bin/nvcc" --version | tail -n 1))"

if [ ! -x "$PY" ]; then
    "$EXP2_UV" venv --python "$EXP2_PYTHON" "$VENV"
fi
source "$VENV/bin/activate"
"$EXP2_UV" pip install "torch==$EXP2_TORCH_VERSION" --index-url "$EXP2_TORCH_INDEX"
"$PY" - <<'PY'
import os
import torch
expected = os.environ.get('EXP2_TORCH_VERSION', '2.13.0')
assert torch.__version__.split('+')[0] == expected, (torch.__version__, expected)
assert torch.version.cuda == '13.0', torch.version.cuda
assert torch.cuda.is_available(), 'container GPU unavailable to campaign Torch'
print(f'Campaign Torch verified: {torch.__version__}, CUDA {torch.version.cuda}')
PY
# Match the CUDA-header bridge used by setup_orb_env.sh on Grace-Blackwell.
TORCH_NVIDIA="$("$PY" -c 'import nvidia,os; print(os.path.join(list(nvidia.__path__)[0],"cu13"))' 2>/dev/null || true)"
if [ -d "$TORCH_NVIDIA/include" ]; then
    for f in "$TORCH_NVIDIA"/include/*; do
        t="$EXP2_CUDA_HOME/include/$(basename "$f")"
        [ -e "$t" ] || ln -s "$f" "$t" 2>/dev/null || true
    done
    for f in "$TORCH_NVIDIA"/lib/lib{cublas,cublasLt,cusparse,cusolver,cusolverMg,cufft,cufftw,curand}.so*; do
        [ -e "$f" ] || continue
        t="$EXP2_CUDA_HOME/lib64/$(basename "$f")"
        [ -e "$t" ] || ln -s "$f" "$t" 2>/dev/null || true
    done
fi
"$EXP2_UV" pip install cmake ninja scikit-build-core pybind11 scipy pytest
CONSTRAINT="$(mktemp)"
trap 'rm -f "$CONSTRAINT"' EXIT
"$PY" -c 'import torch; print(f"torch=={torch.__version__}")' > "$CONSTRAINT"
export CMAKE_PREFIX_PATH="$("$PY" -c 'import torch,os; print(os.path.join(os.path.dirname(torch.__file__),"share","cmake"))')${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"

# The old branch's editable native extensions cannot be assumed ABI-compatible
# with current main. Reinstall all four packages in dependency order.
cd "$REPO_ROOT"
"$EXP2_UV" pip install --no-build-isolation --constraint "$CONSTRAINT" --reinstall-package dynamis_state -e ./dynamis_state
"$EXP2_UV" pip install --no-build-isolation --constraint "$CONSTRAINT" --reinstall-package dynamis_integrator -e ./dynamis_integrator
"$EXP2_UV" pip install --no-build-isolation --constraint "$CONSTRAINT" --reinstall-package dynamis_model -e './dynamis_model[mace-cueq-cu13]'
"$EXP2_UV" pip install --no-build-isolation --constraint "$CONSTRAINT" --reinstall-package dynamis -e ./dynamis

# Check the login-node-cached MPA checkpoint without downloading on compute.
"$PY" - "$MACE_MPA_FILE" <<'PY'
import sys
from mace.calculators import mace_mp
model = mace_mp(model=sys.argv[1], device='cpu', return_raw_model=True)
print(f'MPA medium cached/loaded: cutoff={float(model.r_max)}')
PY

"$PY" - <<'PY'
import torch, mace, cuequivariance_torch
from dynamis_model.nnp.mace import MACEModel, load_raw_mace_model
from dynamis_model.comm.exchanger import GPUDirectExchanger
import dynamis_state.dynamis_state_impl as impl
assert hasattr(impl, 'radius_graph_pbc_select')
assert hasattr(impl, 'extract_halo_info')
print(f'torch={torch.__version__} cuda={torch.version.cuda} MACE/CuEq/Dynamis imports OK')
PY
echo "Built MACE environment: $VENV"
echo "GPU CuEq kernel and parity checks still require a Beta allocation."
