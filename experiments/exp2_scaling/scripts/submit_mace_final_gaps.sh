#!/usr/bin/env bash
# Submit only unresolved MACE endpoints, one Slurm job per cell.
# Run on Beta after collecting the first queue's final JSONs. Dry-run by default.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_mace_lib.sh"
MODE=--dry-run
CH4_DIAGNOSTIC=0
for arg in "$@"; do
    case "$arg" in
        --dry-run|--submit) MODE="$arg" ;;
        --ch4-diagnostic) CH4_DIAGNOSTIC=1 ;;
        *) echo "Usage: $0 [--dry-run|--submit] [--ch4-diagnostic]" >&2; exit 2 ;;
    esac
done
if [ "$MODE" = --submit ]; then export EXP2_DRY_RUN=0; else export EXP2_DRY_RUN=1; fi
RUN_SUFFIX="${EXP2_MACE_RUN_SUFFIX:-r3}"
RESULTS="${EXP2_MACE_RESULTS_DIR:-$EXP_DIR/results_local_cuda}"
LOGS="${EXP2_RESULTS_DIR:-$EXP_DIR/results}/logs"

result_status() {
    local path="$1"
    [ -s "$path" ] || return 1
    awk -F '"' '/"status"[[:space:]]*:/ {print $4; exit}' "$path"
}

submit_if_needed() {
    local family="$1" xyz="$2" atoms="$3" gpu="$4" tag="$5" wall="$6" previous_job="$7"
    local model_id name run_id prior path prior_status
    case "$family" in off) model_id=mace_off24_medium ;; mp) model_id=mace_mpa_medium ;; esac
    name="mace-${family}-${tag}-${gpu}g"
    run_id="${model_id}_gpudirect_strong_${atoms}atoms_${gpu}gpu_${tag}_initial"
    prior="$RESULTS/strong/$run_id/result.json"
    if prior_status="$(result_status "$prior")"; then
        echo "SKIP $name: previous job $previous_job result status=$prior_status ($prior)"
        local traces
        if [ -d "$(dirname "$prior")/timings" ]; then
            traces="$(find "$(dirname "$prior")/timings" -maxdepth 1 -name 'timing_rank*.jsonl.gz' -type f | wc -l)"
        else
            traces=0
        fi
        if [ "$prior_status" = ok ] && [ "$traces" -ne "$gpu" ]; then
            echo "COLLECT $name: result is valid, but only $traces/$gpu timing traces are present locally"
        fi
        return
    fi
    if [ -f "$LOGS/${name}_${previous_job}.out" ] || [ -f "$LOGS/${name}_${previous_job}.err" ]; then
        echo "HOLD $name: previous job $previous_job has logs but no result; check sacct before resubmitting"
        return
    fi
    if [ "$MODE" = --submit ]; then
        test -s "$xyz" || { echo "Missing XYZ: $xyz" >&2; exit 1; }
    fi
    export EXP2_MACE_FAMILY="$family"
    "$SCRIPT_DIR/sbatch_submit.sh" --nodes="$((gpu / 4))" --time="$wall" --job-name="${name}-${RUN_SUFFIX}" \
        "$SCRIPT_DIR/run_mace_multi_node.sbatch" "$xyz" strong "${tag}_${RUN_SUFFIX}" 10 50
}

# CH4 64K/32g: the first result was anomalous and r2 hit Slurm's wall limit
# during its feasibility step. Use r3, preserving both earlier attempts.
CH4="${EXP2_CH4_DATA_DIR:-$EXP2_DATASETS_ROOT/ch4_o2}/ch4_63999_splited.xyz"
CH4_R3="$RESULTS/strong/mace_off24_medium_gpudirect_strong_63999atoms_32gpu_strong64k_${RUN_SUFFIX}/result.json"
if [ "$CH4_DIAGNOSTIC" = 0 ]; then
    echo "CH4 64K/32g: no automatic retry after the 90-minute feasibility-step stall; use --ch4-diagnostic after reviewing the failure."
elif [ -s "$CH4_R3" ]; then
    echo "SKIP CH4 64K/32g: $CH4_R3 already exists"
elif [ -n "$(squeue -h -u "${USER:-$(id -un)}" -n mace-r3-strong64k-32g 2>/dev/null || true)" ]; then
    echo "HOLD CH4 64K/32g: r3 job is already queued or running"
else
    if [ "$MODE" = --submit ]; then exp2_check_venv; test -s "$CH4" || { echo "Missing XYZ: $CH4" >&2; exit 1; }; fi
    export EXP2_MACE_FAMILY=off
    EXP2_MACE_LAUNCH_TIMEOUT_S=1200 "$SCRIPT_DIR/sbatch_submit.sh" --nodes=8 --time=00:30:00 \
        --export=ALL,EXP2_MACE_LAUNCH_TIMEOUT_S=1200 --job-name="mace-r3-strong64k-32g" \
        "$SCRIPT_DIR/run_mace_multi_node.sbatch" "$CH4" strong "strong64k_${RUN_SUFFIX}" 10 50
fi

# Existing 1.02M/32g weak32k result uses the identical XYZ and simulation
# settings; no duplicate strong-tag job is required for the performance curve.
echo "CH4 1.02M/32g: use the successful weak32k-tag result after metadata comparison."
echo "CH4 hero4m: no repeat planned; 2.05M/32g is already demonstrated for MACE."

if [ "$MODE" = --submit ]; then exp2_check_venv; fi
W49="${EXP2_2W49_DATA_DIR:-$EXP2_DATASETS_ROOT/2w49}"
submit_if_needed mp "$W49/2w49_vacuum_openmm.xyz" 138136 32 strong_vacuum 02:00:00 246677
submit_if_needed mp "$W49/2w49_solvated_openmm.xyz" 1148835 32 strong_solvated 03:00:00 246680
APOA="${EXP2_APOA1_XYZ:-$EXP2_DATASETS_ROOT/apoa1/apoa1_vacuum_openmm.xyz}"
submit_if_needed off "$APOA" 92224 32 strong_apoa1 02:00:00 246698
