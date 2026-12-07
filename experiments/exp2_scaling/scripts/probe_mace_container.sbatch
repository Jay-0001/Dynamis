#!/bin/bash
# Check one NVIDIA image per four-GPU Beta allocation; only one rank runs.
#SBATCH --job-name=mace-image-check
#SBATCH --time=00:30:00
set -euo pipefail
SCRIPTS_DIR="${EXP2_SCRIPTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source "$SCRIPTS_DIR/_mace_lib.sh"
IMAGE="${1:-nvcr.io#nvidia/pytorch:26.06-py3}"
echo "Probing image=$IMAGE repo=$REPO_ROOT"
# Slurm may export a whole-node CPU count alongside the 32-CPU task request.
# Match the ORB/MACE runtime launchers: clear both inherited values and give
# srun one explicit task CPU count.
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK
srun --ntasks=1 --ntasks-per-node=1 --cpus-per-task="${EXP2_CPUS_PER_TASK:-32}" --cpu-bind=none \
    --container-image="$IMAGE" \
    --container-mounts="$REPO_ROOT:/workspace/Dynamis" \
    --container-workdir=/workspace/Dynamis \
    python /workspace/Dynamis/experiments/exp2_scaling/scripts/probe_mace_container.py
