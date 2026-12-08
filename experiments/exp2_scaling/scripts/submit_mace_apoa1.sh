#!/usr/bin/env bash
# OFF24 Medium ApoA1 strong scaling; one Slurm job per GPU count.
# Dry-run by default. Submit from the Beta login node with --submit.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_mace_lib.sh"
MODE="${1:---dry-run}"
case "$MODE" in
    --dry-run) export EXP2_DRY_RUN=1 ;;
    --submit) export EXP2_DRY_RUN=0 ;;
    *) echo "Usage: $0 [--dry-run|--submit]" >&2; exit 2 ;;
esac
export EXP2_MACE_FAMILY=off
XYZ="${EXP2_APOA1_XYZ:-$EXP2_DATASETS_ROOT/apoa1/apoa1_vacuum_openmm.xyz}"
RUN_SUFFIX="${EXP2_MACE_RUN_SUFFIX:-initial}"
TAG="strong_apoa1_${RUN_SUFFIX}"

if [ "$MODE" = --submit ]; then
    exp2_check_venv
    mace_require_model
    test -s "$XYZ" || { echo "Missing ApoA1 XYZ: $XYZ" >&2; exit 1; }
    "$PY" "$SCRIPT_DIR/preflight_mace_xyz.py" "$XYZ" \
        --model-family off --model "$(mace_model_spec)"
fi

echo "ApoA1 OFF24 Medium: xyz=$XYZ CuEq=required parity=waived_for_performance"
for gpu in 1 2 4 8 16 32; do
    name="mace-off-apoa1-${gpu}g"
    if (( gpu <= 4 )); then
        "$SCRIPT_DIR/sbatch_submit.sh" --time=02:00:00 --job-name="$name" \
            "$SCRIPT_DIR/run_mace_single_node.sbatch" "$XYZ" "$gpu" strong "$TAG" 10 50
    else
        "$SCRIPT_DIR/sbatch_submit.sh" --nodes="$((gpu / 4))" --time=02:00:00 --job-name="$name" \
            "$SCRIPT_DIR/run_mace_multi_node.sbatch" "$XYZ" strong "$TAG" 10 50
    fi
done
