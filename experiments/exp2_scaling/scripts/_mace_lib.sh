#!/usr/bin/env bash
# MACE-specific environment layered on the shared exp2 cluster setup.
_MACE_SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$_MACE_SCRIPTS/_lib.sh"
VENV="${EXP2_MACE_VENV:-$REPO_ROOT/.venv-mace-exp2}"
PY="$VENV/bin/python"
TORCHRUN="$VENV/bin/torchrun"
MACE_OFF24_URL="https://raw.githubusercontent.com/ACEsuit/mace-off/main/mace_off24/MACE-OFF24_medium.model"
MACE_OFF24_FILE="${EXP2_MACE_OFF24_FILE:-$HOME/.cache/mace/MACE-OFF24_medium.model}"
# MACE 0.3.16 loads trusted full-module checkpoints without weights_only=.
# PyTorch 2.13 otherwise defaults to the restricted tensor-only loader.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

mace_model_spec() {
    case "${EXP2_MACE_FAMILY:-off}" in
        off) printf '%s' "${EXP2_MACE_MODEL:-$MACE_OFF24_FILE}" ;;
        mp) printf '%s' "${EXP2_MACE_MODEL:-medium-mpa-0}" ;;
        *) echo "Unsupported EXP2_MACE_FAMILY" >&2; return 2 ;;
    esac
}

mace_require_model() {
    if [ "${EXP2_MACE_FAMILY:-off}" = off ] && [ ! -f "$(mace_model_spec)" ]; then
        echo "OFF24 checkpoint missing: $(mace_model_spec)" >&2
        echo "Run bash experiments/exp2_scaling/scripts/setup_mace_env.sh on the login node." >&2
        exit 1
    fi
}
