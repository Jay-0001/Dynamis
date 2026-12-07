#!/bin/bash
# One MACE CuEq E2E scaling cell, four ranks per allocated Beta node.
# Args: XYZ path, study, tag, warmup, timed.
#SBATCH --job-name=mace-multinode
#SBATCH --time=01:30:00
set -euo pipefail
source "${EXP2_SCRIPTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}/_mace_lib.sh"
if [ "${MACE_IN_CONTAINER:-0}" != 1 ]; then
    export EXP2_CUDA_HOME=/usr/local/cuda
    NNODES="${SLURM_NNODES:?Slurm nodes required}"
    unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK
    srun --ntasks="$NNODES" --ntasks-per-node=1 --cpus-per-task="${EXP2_CPUS_PER_TASK:-32}" --cpu-bind=none \
        --container-image="$MACE_IMAGE" --container-mounts="$HOME:$HOME" \
        --container-workdir="$REPO_ROOT" \
        env MACE_IN_CONTAINER=1 bash "$SCRIPTS_DIR/run_mace_multi_node.sbatch" "$@"
    exit $?
fi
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
"$TORCHRUN" --nnodes="$NNODES" --nproc-per-node="$GPN" \
    --rdzv-backend=c10d --rdzv-endpoint="${MASTER_ADDR}:${EXP2_MASTER_PORT:-29530}" \
    --rdzv-id="${SLURM_JOB_ID}" \
    "$EXP_DIR/drivers/run_mace_scaling.py" --input "$XYZ" \
    --model-family "${EXP2_MACE_FAMILY:-off}" --model "$MODEL" \
    --exchanger gpudirect --study "$STUDY" --tag "$TAG" \
    --warmup-steps "$WU" --timed-steps "$TD" \
    --output-dir "$RESULTS_DIR"
