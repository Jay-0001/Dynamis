#!/bin/bash
# One MACE CuEq E2E scaling cell, W=1/2/4 in a four-GPU Beta allocation.
# Args: XYZ path, active GPU count, study, tag, warmup, timed.
#SBATCH --job-name=mace-1node
#SBATCH --time=01:30:00
set -euo pipefail
source "${EXP2_SCRIPTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}/_mace_lib.sh"
mace_container_single "$SCRIPTS_DIR/run_mace_single_node.sbatch" "$@"
exp2_check_venv
exp2_export_runtime
mace_require_model
export NVIDIA_TF32_OVERRIDE=0
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
XYZ="${1:?XYZ required}"
W="${2:?GPU count required}"
STUDY="${3:-strong}"
TAG="${4:-probe}"
WU="${5:-10}"
TD="${6:-50}"
case "$W" in 1|2|4) ;; *) echo "W must be 1, 2 or 4" >&2; exit 2;; esac
test -f "$XYZ" || { echo "Missing XYZ: $XYZ" >&2; exit 1; }
MODEL="$(mace_model_spec)"
mkdir -p "$RESULTS_DIR"
echo "MACE E2E: xyz=$XYZ family=${EXP2_MACE_FAMILY:-off} model=$MODEL W=$W study=$STUDY tag=$TAG"
"$TORCHRUN" --standalone --nproc_per_node="$W" \
    "$EXP_DIR/drivers/run_mace_scaling.py" --input "$XYZ" \
    --model-family "${EXP2_MACE_FAMILY:-off}" --model "$MODEL" \
    --exchanger gpudirect --study "$STUDY" --tag "$TAG" \
    --warmup-steps "$WU" --timed-steps "$TD" \
    --output-dir "$RESULTS_DIR"
