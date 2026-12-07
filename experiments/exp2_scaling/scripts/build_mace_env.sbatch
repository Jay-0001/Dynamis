#!/bin/bash
# Build the MACE campaign environment on one beta_test GPU.
#SBATCH --job-name=mace-env-build
#SBATCH --time=01:00:00
set -euo pipefail
SCRIPTS_DIR="${EXP2_SCRIPTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
bash "$SCRIPTS_DIR/setup_mace_env.sh"
