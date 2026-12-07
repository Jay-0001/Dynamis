#!/bin/bash
# Validate one XYZ and write a representative parity sample in the build image.
# Args: XYZ path, sample output path. Model family comes from EXP2_MACE_FAMILY.
#SBATCH --job-name=mace-xyz-check
#SBATCH --time=00:30:00
set -euo pipefail
source "${EXP2_SCRIPTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}/_mace_lib.sh"
mace_container_single "$SCRIPTS_DIR/preflight_mace_xyz.sbatch" "$@"
exp2_check_venv
mace_require_model
XYZ="${1:?XYZ path required}"
SAMPLE="${2:?Sample output path required}"
test -f "$XYZ" || { echo "Missing XYZ: $XYZ" >&2; exit 1; }
mkdir -p "$(dirname "$SAMPLE")"
"$PY" "$SCRIPTS_DIR/preflight_mace_xyz.py" "$XYZ" \
    --model-family "${EXP2_MACE_FAMILY:-off}" --model "$(mace_model_spec)" \
    --sample-out "$SAMPLE"
