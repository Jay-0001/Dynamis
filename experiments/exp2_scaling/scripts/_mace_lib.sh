#!/usr/bin/env bash
# MACE-specific environment layered on the shared exp2 cluster setup.
_MACE_SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$_MACE_SCRIPTS/_lib.sh"
RESULTS_DIR="${EXP2_MACE_RESULTS_DIR:-$EXP_DIR/results_local_cuda}"
VENV="${EXP2_MACE_VENV:-$REPO_ROOT/.venv-mace-exp2-local-cuda}"
PY="$VENV/bin/python"
TORCHRUN="$VENV/bin/torchrun"
MACE_OFF24_URL="https://raw.githubusercontent.com/ACEsuit/mace-off/main/mace_off24/MACE-OFF24_medium.model"
MACE_OFF24_FILE="${EXP2_MACE_OFF24_FILE:-$HOME/.cache/mace/MACE-OFF24_medium.model}"
MACE_MPA_URL="https://github.com/ACEsuit/mace-mp/releases/download/mace_mpa_0/mace-mpa-0-medium.model"
MACE_MPA_FILE="${EXP2_MACE_MPA_FILE:-$HOME/.cache/mace/mace-mpa-0-medium.model}"
# MACE 0.3.16 loads trusted full-module checkpoints without weights_only=.
# PyTorch 2.13 otherwise defaults to the restricted tensor-only loader.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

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
