#!/bin/bash
# Build the MACE campaign environment inside the CUDA 13.0 development image.
#SBATCH --job-name=mace-env-build
#SBATCH --time=02:00:00
set -euo pipefail
SCRIPTS_DIR="${EXP2_SCRIPTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source "$SCRIPTS_DIR/_mace_lib.sh"
IMAGE="${EXP2_MACE_BUILD_IMAGE:-nvcr.io#nvidia/pytorch:25.08-py3}"
export EXP2_CUDA_HOME=/usr/local/cuda
echo "Building MACE in $IMAGE with CUDA toolkit $EXP2_CUDA_HOME"
# Beta can export conflicting whole-node and task CPU counts into batch jobs.
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK
srun --ntasks=1 --ntasks-per-node=1 --cpus-per-task="${EXP2_CPUS_PER_TASK:-32}" --cpu-bind=none \
    --container-image="$IMAGE" \
    --container-mounts="$HOME:$HOME" \
    --container-workdir="$REPO_ROOT" \
    bash "$SCRIPTS_DIR/setup_mace_env.sh"
