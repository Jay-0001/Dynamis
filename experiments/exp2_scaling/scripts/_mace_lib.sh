#!/usr/bin/env bash
# MACE-specific environment layered on the shared exp2 cluster setup.
_MACE_SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$_MACE_SCRIPTS/_lib.sh"
VENV="${EXP2_MACE_VENV:-$REPO_ROOT/.venv-mace-exp2}"
PY="$VENV/bin/python"
TORCHRUN="$VENV/bin/torchrun"
MACE_OFF24_URL="https://raw.githubusercontent.com/ACEsuit/mace-off/main/mace_off24/MACE-OFF24_medium.model"
MACE_OFF24_FILE="${EXP2_MACE_OFF24_FILE:-$HOME/.cache/mace/MACE-OFF24_medium.model}"
MACE_MPA_URL="https://github.com/ACEsuit/mace-mp/releases/download/mace_mpa_0/mace-mpa-0-medium.model"
MACE_MPA_FILE="${EXP2_MACE_MPA_FILE:-$HOME/.cache/mace/mace-mpa-0-medium.model}"
# MACE 0.3.16 loads trusted full-module checkpoints without weights_only=.
# PyTorch 2.13 otherwise defaults to the restricted tensor-only loader.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
MACE_IMAGE="${EXP2_MACE_BUILD_IMAGE:-nvcr.io#nvidia/pytorch:25.08-py3}"

# The shared venv was compiled in this image. Keep the same CUDA user-space
# libraries and toolkit for probes and E2E runs.
mace_container_single() {
    if [ "${MACE_IN_CONTAINER:-0}" = 1 ]; then return 0; fi
    export EXP2_CUDA_HOME=/usr/local/cuda
    unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK
    srun --ntasks=1 --ntasks-per-node=1 --cpus-per-task="${EXP2_CPUS_PER_TASK:-32}" --cpu-bind=none \
        --container-image="$MACE_IMAGE" --container-mounts="$HOME:$HOME" \
        --container-workdir="$REPO_ROOT" \
        env MACE_IN_CONTAINER=1 bash "$1" "${@:2}"
    exit $?
}

mace_model_spec() {
    case "${EXP2_MACE_FAMILY:-off}" in
        off) printf '%s' "${EXP2_MACE_MODEL:-$MACE_OFF24_FILE}" ;;
        mp) printf '%s' "${EXP2_MACE_MODEL:-$MACE_MPA_FILE}" ;;
        *) echo "Unsupported EXP2_MACE_FAMILY" >&2; return 2 ;;
    esac
}

mace_require_model() {
    if [ ! -f "$(mace_model_spec)" ]; then
        echo "MACE checkpoint missing: $(mace_model_spec)" >&2
        echo "Run bash experiments/exp2_scaling/scripts/cache_mace_checkpoints.sh on the login node." >&2
        exit 1
    fi
}
