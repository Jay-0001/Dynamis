#!/bin/bash
# Check one NVIDIA image per four-GPU Beta allocation; only one rank runs.
#SBATCH --job-name=mace-image-check
#SBATCH --time=00:30:00
set -euo pipefail
SCRIPTS_DIR="${EXP2_SCRIPTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source "$SCRIPTS_DIR/_mace_lib.sh"
IMAGE="${1:-nvcr.io#nvidia/pytorch:26.06-py3}"
echo "Probing image=$IMAGE repo=$REPO_ROOT"
srun --ntasks=1 --ntasks-per-node=1 --cpu-bind=none \
    --container-image="$IMAGE" \
    --container-mounts="$REPO_ROOT:/workspace/Dynamis" \
    --container-workdir=/workspace/Dynamis \
    python /workspace/Dynamis/experiments/exp2_scaling/scripts/probe_mace_container.py
