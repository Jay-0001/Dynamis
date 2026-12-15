#!/usr/bin/env bash
# Run matched OFF24/MPA CuEq parity probes as independent Beta jobs.
# Dry-run by default. Diagnostic jobs save the observed classification even
# when strict parity fails; add --strict to make a mismatch fail the job.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_mace_lib.sh"
# Keep the two campaign checkpoints distinct even if a previous shell session
# set a one-off model override for a different experiment.
unset EXP2_MACE_MODEL

MODE=--dry-run
PARITY_MODE=diagnostic
for arg in "$@"; do
    case "$arg" in
        --dry-run|--submit) MODE="$arg" ;;
        --strict) PARITY_MODE=strict ;;
        *) echo "Usage: $0 [--dry-run|--submit] [--strict]" >&2; exit 2 ;;
    esac
done
if [ "$MODE" = --submit ]; then
    export EXP2_DRY_RUN=0
    exp2_check_venv
else
    export EXP2_DRY_RUN=1
fi

CH4="${EXP2_CH4_DATA_DIR:-$EXP2_DATASETS_ROOT/ch4_o2}/ch4_8001_splited.xyz"
if [ "$MODE" = --submit ]; then
    test -s "$CH4" || { echo "Missing XYZ: $CH4" >&2; exit 1; }
    for family in off mp; do
        EXP2_MACE_FAMILY="$family" mace_require_model
    done
fi

for family in off mp; do
    for case_name in builtin ch4_8k; do
        input=builtin
        wall=00:10:00
        if [ "$case_name" = ch4_8k ]; then
            input="$CH4"
            wall=00:30:00
        fi
        name="mace-parity-${family}-${case_name}"
        echo "Submitting $name ($PARITY_MODE, CuEq, TF32 disabled)"
        "$SCRIPT_DIR/sbatch_submit.sh" \
            --time="$wall" --job-name="$name" \
            --export="ALL,EXP2_MACE_FAMILY=$family" \
            "$SCRIPT_DIR/probe_mace_gate.sbatch" "$input" "$PARITY_MODE"
    done
done
