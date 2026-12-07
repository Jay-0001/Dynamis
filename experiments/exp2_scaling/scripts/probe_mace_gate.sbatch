#!/bin/bash
# One strict standalone-vs-two-rank CuEq parity probe per allocation.
# Argument: builtin (default) or path to a representative XYZ.
#SBATCH --job-name=mace-parity
#SBATCH --time=00:10:00
set -euo pipefail
source "${EXP2_SCRIPTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}/_mace_lib.sh"
mace_container_single "$SCRIPTS_DIR/probe_mace_gate.sbatch" "$@"
exp2_check_venv
exp2_export_runtime
mace_require_model
export NVIDIA_TF32_OVERRIDE=0
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0

INPUT="${1:-builtin}"
FAMILY="${EXP2_MACE_FAMILY:-off}"
MODEL="$(mace_model_spec)"
OUT="$RESULTS_DIR/probes/mace_${FAMILY}_${SLURM_JOB_ID}"
mkdir -p "$OUT"
EXTRA=()
if [ "$INPUT" != builtin ]; then
    test -f "$INPUT" || { echo "Missing XYZ: $INPUT (fetch ch4_o2 with experiments/exp_datasets/scripts/download_zenodo.sh, or copy the shared dataset)" >&2; exit 1; }
    EXTRA=(--xyz-path "$INPUT")
fi
echo "MACE CuEq parity: family=$FAMILY model=$MODEL input=$INPUT output=$OUT"
"$PY" "$REPO_ROOT/dynamis_model/tests/mace/mace_standalone_reference.py" \
    --model-family "$FAMILY" --model "$MODEL" --enable-cueq \
    --precision-policy no_tf32 "${EXTRA[@]}" \
    --output "$OUT/reference.pt" --output-json "$OUT/reference.json"
"$TORCHRUN" --standalone --nproc_per_node=2 \
    "$REPO_ROOT/dynamis_model/tests/mace/test_mace_model.py" run-distributed \
    --model-family "$FAMILY" --model "$MODEL" --enable-cueq \
    --precision-policy no_tf32 "${EXTRA[@]}" \
    --reference-artifact "$OUT/reference.pt" --strict-parity \
    --output-json "$OUT/distributed.json"
echo "PASS: $OUT/distributed.json"
