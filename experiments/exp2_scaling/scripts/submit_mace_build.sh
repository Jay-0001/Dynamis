#!/usr/bin/env bash
# Build-only exception: beta_test permits one GPU; scaling uses sbatch_submit.sh.
set -euo pipefail
SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd "$SCRIPTS_DIR/.." && pwd)"
source "$EXP_DIR/cluster.env"
LOG_DIR="${EXP2_RESULTS_DIR:-$EXP_DIR/results}/logs"
mkdir -p "$LOG_DIR"
sbatch --account="$EXP2_ACCOUNT" \
    --partition="$EXP2_TEST_PARTITION" --qos="$EXP2_TEST_QOS" \
    --nodes=1 --ntasks=1 --gres=gpu:1 \
    --cpus-per-task=16 --mem=64G --time=01:00:00 \
    --output="$LOG_DIR/%x_%j.out" --error="$LOG_DIR/%x_%j.err" \
    "$SCRIPTS_DIR/build_mace_env.sbatch"
