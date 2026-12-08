#!/bin/bash
# One MACE CuEq E2E scaling cell, four ranks per allocated Beta node.
# Args: XYZ path, study, tag, warmup, timed.
#SBATCH --job-name=mace-multinode
#SBATCH --time=01:30:00
set -euo pipefail
source "${EXP2_SCRIPTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}/_mace_lib.sh"
exp2_check_venv
exp2_export_runtime
mace_require_model
export NVIDIA_TF32_OVERRIDE=0
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
XYZ="${1:?XYZ required}"
STUDY="${2:-strong}"
TAG="${3:-probe}"
WU="${4:-10}"
TD="${5:-50}"
test -f "$XYZ" || { echo "Missing XYZ: $XYZ" >&2; exit 1; }
NNODES="${SLURM_NNODES:?Slurm nodes required}"
test "$NNODES" -ge 2 || { echo "Use single-node launcher for W<=4" >&2; exit 2; }
GPN="${EXP2_GPUS_PER_NODE:-4}"
MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
MODEL="$(mace_model_spec)"
mkdir -p "$RESULTS_DIR"
echo "MACE E2E: xyz=$XYZ family=${EXP2_MACE_FAMILY:-off} model=$MODEL nodes=$NNODES W=$((NNODES*GPN))"
echo "MACE stage=launch time=$(date -Is) job=${SLURM_JOB_ID:-none}"
trap 'rc=$?; echo "MACE stage=exit time=$(date -Is) status=$rc job=${SLURM_JOB_ID:-none}"' EXIT
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK
TIMEOUT_CMD=()
if [ "${EXP2_MACE_LAUNCH_TIMEOUT_S:-0}" -gt 0 ]; then
    TIMEOUT_CMD=(timeout --signal=TERM --kill-after=60 "${EXP2_MACE_LAUNCH_TIMEOUT_S}s")
    echo "MACE external launch timeout: ${EXP2_MACE_LAUNCH_TIMEOUT_S}s"
fi
"${TIMEOUT_CMD[@]}" srun --ntasks="$NNODES" --ntasks-per-node=1 --cpus-per-task="${EXP2_CPUS_PER_TASK:-32}" --cpu-bind=none \
    "$TORCHRUN" --nnodes="$NNODES" --nproc-per-node="$GPN" \
    --rdzv-backend=c10d --rdzv-endpoint="${MASTER_ADDR}:${EXP2_MASTER_PORT:-29530}" \
    --rdzv-id="${SLURM_JOB_ID}" \
    "$EXP_DIR/drivers/run_mace_scaling.py" --input "$XYZ" \
    --model-family "${EXP2_MACE_FAMILY:-off}" --model "$MODEL" \
    --exchanger gpudirect --study "$STUDY" --tag "$TAG" \
    --warmup-steps "$WU" --timed-steps "$TD" \
    --build-timeout-s "${EXP2_MACE_BUILD_TIMEOUT_S:-480}" \
    --step-timeout-s "${EXP2_MACE_STEP_TIMEOUT_S:-120}" \
    --output-dir "$RESULTS_DIR"
