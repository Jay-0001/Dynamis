#!/usr/bin/env bash
# Independent OFF24/MPA 2W49 scaling jobs. Auto-select checkpoint on the login node.
# Dry-run defaults to OFF24; --submit checks both XYZs and falls back to MPA.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_mace_lib.sh"
DATA="${EXP2_2W49_DATA_DIR:-$EXP2_DATASETS_ROOT/2w49}"
MODE="${1:---dry-run}"
case "$MODE" in --dry-run) export EXP2_DRY_RUN=1 ;; --submit) export EXP2_DRY_RUN=0 ;; *) echo "Usage: $0 [--dry-run|--submit]" >&2; exit 2 ;; esac
VAC="$DATA/2w49_vacuum_openmm.xyz"
SOL="$DATA/2w49_solvated_openmm.xyz"
FAMILY="${EXP2_MACE_FAMILY:-auto}"
RUN_SUFFIX="${EXP2_MACE_RUN_SUFFIX:-initial}"
case "$FAMILY" in auto|off|mp) ;; *) echo "EXP2_MACE_FAMILY must be auto, off or mp" >&2; exit 2 ;; esac

check_family() {
    local candidate="$1" xyz
    export EXP2_MACE_FAMILY="$candidate"
    test -s "$(mace_model_spec)" || return 1
    for xyz in "$VAC" "$SOL"; do
        "$PY" "$SCRIPT_DIR/preflight_mace_xyz.py" "$xyz" \
            --model-family "$candidate" --model "$(mace_model_spec)" || return 1
    done
}

if [ "$MODE" = --submit ]; then
    exp2_check_venv
    test -s "$VAC" && test -s "$SOL" || { echo "2W49 vacuum or solvated XYZ missing in $DATA" >&2; exit 1; }
    if [ "$FAMILY" = auto ]; then
        if check_family off; then FAMILY=off
        elif check_family mp; then FAMILY=mp
        else echo "Neither OFF24 nor MPA supports both 2W49 XYZ files; no jobs submitted" >&2; exit 1
        fi
    else
        check_family "$FAMILY" || { echo "Checkpoint species check failed; no jobs submitted" >&2; exit 1; }
    fi
else
    [ "$FAMILY" = auto ] && FAMILY=off
    echo "Dry-run assumes family=$FAMILY; --submit will verify species and select OFF24/MPA."
fi
export EXP2_MACE_FAMILY="$FAMILY"
echo "2W49 family=$FAMILY CuEq=required parity=waived_for_performance"

submit_cell() {
    local xyz="$1" gpu="$2" tag="$3" wall="$4"
    local name="mace-${FAMILY}-${tag}-${gpu}g"
    if (( gpu <= 4 )); then
        "$SCRIPT_DIR/sbatch_submit.sh" --time="$wall" --job-name="$name" \
            "$SCRIPT_DIR/run_mace_single_node.sbatch" "$xyz" "$gpu" strong "${tag}_${RUN_SUFFIX}" 10 50
    else
        "$SCRIPT_DIR/sbatch_submit.sh" --nodes="$((gpu / 4))" --time="$wall" --job-name="$name" \
            "$SCRIPT_DIR/run_mace_multi_node.sbatch" "$xyz" strong "${tag}_${RUN_SUFFIX}" 10 50
    fi
}

# Sparse vacuum filament; 1 GPU is a feasibility point, and later cells are independent.
for gpu in 1 2 4 8 16 32; do submit_cell "$VAC" "$gpu" strong_vacuum 02:00:00; done
# Solvated ~1.15M structure; start at 8 GPUs near the completed CH4 1.02M/8g cell.
for gpu in 8 16 32; do submit_cell "$SOL" "$gpu" strong_solvated 03:00:00; done
