#!/bin/bash
# One standalone-vs-two-rank CuEq parity probe per allocation.
# Args: builtin (default) or XYZ path; strict (default) or diagnostic.
#SBATCH --job-name=mace-parity
#SBATCH --time=00:10:00
set -euo pipefail
source "${EXP2_SCRIPTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}/_mace_lib.sh"
exp2_check_venv
exp2_export_runtime
mace_require_model
export NVIDIA_TF32_OVERRIDE=0
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0

INPUT="${1:-builtin}"
MODE="${2:-strict}"
case "$MODE" in
    strict) PARITY_ARGS=(--strict-parity) ;;
    diagnostic) PARITY_ARGS=() ;;
    *) echo "Mode must be strict or diagnostic" >&2; exit 2 ;;
esac
FAMILY="${EXP2_MACE_FAMILY:-off}"
MODEL="$(mace_model_spec)"
OUT="$RESULTS_DIR/probes/mace_${FAMILY}_${SLURM_JOB_ID}"
mkdir -p "$OUT"
EXTRA=()
if [ "$INPUT" != builtin ]; then
    test -f "$INPUT" || { echo "Missing XYZ: $INPUT" >&2; exit 1; }
    EXTRA=(--xyz-path "$INPUT")
fi
echo "MACE CuEq parity: family=$FAMILY model=$MODEL input=$INPUT mode=$MODE output=$OUT"
"$PY" "$REPO_ROOT/dynamis_model/tests/mace/mace_standalone_reference.py" \
    --model-family "$FAMILY" --model "$MODEL" --enable-cueq \
    --precision-policy no_tf32 "${EXTRA[@]}" \
    --output "$OUT/reference.pt" --output-json "$OUT/reference.json"
"$TORCHRUN" --standalone --nproc_per_node=2 \
    "$REPO_ROOT/dynamis_model/tests/mace/test_mace_model.py" run-distributed \
    --model-family "$FAMILY" --model "$MODEL" --enable-cueq \
    --precision-policy no_tf32 "${EXTRA[@]}" \
    --reference-artifact "$OUT/reference.pt" "${PARITY_ARGS[@]}" \
    --output-json "$OUT/distributed.json"
"$PY" - "$OUT/distributed.json" <<'PY'
import json
import sys

path = sys.argv[1]
with open(path, encoding="utf-8") as stream:
    result = json.load(stream)
parity = result["parity"]
print(
    f"PARITY {result['mismatch_classification']}: "
    f"energy_error={parity['explicit_energy_abs_error']} "
    f"energy_error_per_atom={parity['explicit_energy_abs_error_per_atom']} "
    f"force_mae={parity['explicit_force_mae']} "
    f"force_max_abs={parity['explicit_force_max_abs']} "
    f"result={path}"
)
PY
