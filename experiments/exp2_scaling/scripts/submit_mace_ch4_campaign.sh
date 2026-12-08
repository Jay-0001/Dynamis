#!/usr/bin/env bash
# Submit one Slurm job per CH4/O2 scaling cell. Dry-run unless --submit is given.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$EXP_DIR/../.." && pwd)"
DATA="${EXP2_CH4_DATA_DIR:-$REPO_ROOT/experiments/exp_datasets/zenodo/ch4_o2}"
if [ "${1:---dry-run}" = --submit ]; then
    export EXP2_DRY_RUN=0
elif [ "${1:---dry-run}" = --dry-run ]; then
    export EXP2_DRY_RUN=1
else
    echo "Usage: $0 [--dry-run|--submit]" >&2
    exit 2
fi
test -x "$REPO_ROOT/.venv-mace-exp2-local-cuda/bin/torchrun" || {
    echo "Local CUDA MACE venv missing; build it before submitting." >&2
    exit 1
}
for n in 8001 16002 32004 63999 127998 255996 512001 1024002 2048004 4095999; do
    test -s "$DATA/ch4_${n}_splited.xyz" || {
        echo "Missing CH4/O2 XYZ: $DATA/ch4_${n}_splited.xyz" >&2
        exit 1
    }
done
submit_cell() {
    local n="$1" w="$2" study="$3" tag="$4" wall="$5" timed="${6:-50}"
    local xyz="$DATA/ch4_${n}_splited.xyz"
    local name="mace-${tag}-${w}g"
    if (( w <= 4 )); then
        "$SCRIPT_DIR/sbatch_submit.sh" --time="$wall" --job-name="$name" \
            "$SCRIPT_DIR/run_mace_single_node.sbatch" "$xyz" "$w" "$study" "$tag" 10 "$timed"
    else
        "$SCRIPT_DIR/sbatch_submit.sh" --nodes="$((w / 4))" --time="$wall" --job-name="$name" \
            "$SCRIPT_DIR/run_mace_multi_node.sbatch" "$xyz" "$study" "$tag" 10 "$timed"
    fi
}
# Each call above creates a separate job. Use regular beta/priority QoS.
for w in 1 2 4 8 16 32; do submit_cell 8001 "$w" strong strong8k 00:30:00; done
for w in 1 2 4 8 16 32; do submit_cell 63999 "$w" strong strong64k 00:45:00; done
for w in 2 4 8 16 32; do submit_cell 255996 "$w" strong strong256k 01:30:00; done
for w in 8 16 32; do submit_cell 1024002 "$w" strong strong1m 02:00:00; done
weak16=(16002 32004 63999 127998 255996 512001)
weak32=(32004 63999 127998 255996 512001 1024002)
weak64=(63999 127998 255996 512001 1024002 2048004)
weak128=(127998 255996 512001 1024002 2048004 4095999)
world=(1 2 4 8 16 32)
for i in "${!world[@]}"; do
    submit_cell "${weak16[$i]}" "${world[$i]}" weak weak16k 00:45:00
    submit_cell "${weak32[$i]}" "${world[$i]}" weak weak32k 01:30:00
    submit_cell "${weak64[$i]}" "${world[$i]}" weak weak64k 01:30:00
    submit_cell "${weak128[$i]}" "${world[$i]}" weak weak128k 02:00:00
done
submit_cell 2048004 32 hero hero2m 02:00:00
submit_cell 4095999 32 hero hero4m 02:00:00 20
