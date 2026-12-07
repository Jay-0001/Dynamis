#!/bin/bash
# Build the separate MACE environment with the user-owned CUDA 13.0 toolkit.
#SBATCH --job-name=mace-env-build
#SBATCH --time=02:00:00
set -euo pipefail
SCRIPTS_DIR="${EXP2_SCRIPTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source "$SCRIPTS_DIR/_mace_lib.sh"
test -x "$EXP2_CUDA_HOME/bin/nvcc" || {
    echo "CUDA toolkit missing at $EXP2_CUDA_HOME/bin/nvcc" >&2
    exit 1
}
echo "Building MACE with local toolkit $EXP2_CUDA_HOME"
bash "$SCRIPTS_DIR/setup_mace_env.sh"
