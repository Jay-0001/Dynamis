#!/bin/bash
# Build the MACE campaign environment on one allocated Beta compute node.
#SBATCH --job-name=mace-env-build
#SBATCH --time=02:00:00
set -euo pipefail
SCRIPTS_DIR="${EXP2_SCRIPTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
bash "$SCRIPTS_DIR/setup_mace_env.sh"
