#!/usr/bin/env bash
# Submit the ORB-comparable CH4/O2 gaps as independent local-CUDA MACE jobs.
# Dry-run is the default. Run from the Beta login node with --submit.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_mace_lib.sh"
DATA="${EXP2_CH4_DATA_DIR:-$EXP2_DATASETS_ROOT/ch4_o2}"
MODE="${1:---dry-run}"
case "$MODE" in --dry-run) export EXP2_DRY_RUN=1 ;; --submit) export EXP2_DRY_RUN=0 ;; *) echo "Usage: $0 [--dry-run|--submit]" >&2; exit 2 ;; esac
export EXP2_MACE_FAMILY=off
RUN_SUFFIX="${EXP2_MACE_RUN_SUFFIX:-r2}"
if [ "$MODE" = --submit ]; then
    exp2_check_venv
    mace_require_model
    for atoms in 63999 1024002 4095999; do
        test -s "$DATA/ch4_${atoms}_splited.xyz" || {
            echo "Missing XYZ: $DATA/ch4_${atoms}_splited.xyz" >&2; exit 1;
        }
    done
fi

submit_cell() {
    local atoms="$1" gpu="$2" study="$3" tag="$4" wall="$5" timed="${6:-50}" build_timeout="${7:-480}"
    local xyz="$DATA/ch4_${atoms}_splited.xyz"
    if [ "$MODE" = --submit ]; then test -s "$xyz" || { echo "Missing XYZ: $xyz" >&2; exit 1; }; fi
    local name="mace-${RUN_SUFFIX}-${tag}-${gpu}g"
    if (( gpu <= 4 )); then
        EXP2_MACE_BUILD_TIMEOUT_S="$build_timeout" "$SCRIPT_DIR/sbatch_submit.sh" --time="$wall" --job-name="$name" \
            "$SCRIPT_DIR/run_mace_single_node.sbatch" "$xyz" "$gpu" "$study" "${tag}_${RUN_SUFFIX}" 10 "$timed"
    else
        EXP2_MACE_BUILD_TIMEOUT_S="$build_timeout" "$SCRIPT_DIR/sbatch_submit.sh" --nodes="$((gpu / 4))" --time="$wall" --job-name="$name" \
            "$SCRIPT_DIR/run_mace_multi_node.sbatch" "$xyz" "$study" "${tag}_${RUN_SUFFIX}" 10 "$timed"
    fi
}

# A healthy weak32k/32g run used the same 1.02M XYZ that timed out as strong1m/32g.
# Keep the standard 10+50 method; inspect the rank traces of the 64K outlier.
submit_cell 63999 32 strong strong64k 01:30:00
submit_cell 1024002 32 strong strong1m 03:00:00 50 900
submit_cell 1024002 16 weak weak64k 03:00:00
# The 4.10M point is both weak128k/32g and a hero candidate. One job tests feasibility.
submit_cell 4095999 32 hero hero4m 04:00:00 20 1800
