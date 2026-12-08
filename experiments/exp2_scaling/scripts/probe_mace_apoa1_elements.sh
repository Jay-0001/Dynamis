#!/usr/bin/env bash
# Check ApoA1 species against both cached MACE checkpoints without a GPU job.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_mace_lib.sh"
XYZ="${1:-$EXP2_DATASETS_ROOT/apoa1/apoa1_vacuum_openmm.xyz}"
test -s "$XYZ" || { echo "Missing ApoA1 XYZ: $XYZ" >&2; exit 1; }
exp2_check_venv
for family in off mp; do
    export EXP2_MACE_FAMILY="$family"
    checkpoint="$(mace_model_spec)"
    if [ ! -s "$checkpoint" ]; then
        echo "$family: checkpoint missing: $checkpoint"
        continue
    fi
    echo "Checking $family against $XYZ"
    if "$PY" "$SCRIPT_DIR/preflight_mace_xyz.py" "$XYZ" \
        --model-family "$family" --model "$checkpoint"; then
        echo "$family: SUPPORTED"
    else
        echo "$family: UNSUPPORTED or preflight failed"
    fi
done
