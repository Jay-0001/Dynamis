#!/usr/bin/env bash
# Read-only login-node checks for the MACE build. No Slurm allocation or build.
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_mace_lib.sh"

failures=0
pass() { printf 'PASS  %s\n' "$*"; }
warn() { printf 'WARN  %s\n' "$*"; }
fail() { printf 'FAIL  %s\n' "$*"; failures=$((failures + 1)); }

printf 'MACE build preflight (read-only, no GPU allocation)\n'
printf 'repo=%s\nvenv=%s\n' "$REPO_ROOT" "$VENV"

if uv_path="$(command -v "$EXP2_UV" 2>/dev/null)"; then
    pass "uv=$uv_path ($("$EXP2_UV" --version))"
else
    fail "uv unavailable (EXP2_UV=$EXP2_UV); install it in shared home or set EXP2_UV in cluster.local.env"
fi

if [ -x "$EXP2_CUDA_HOME/bin/nvcc" ]; then
    pass "CUDA toolkit=$EXP2_CUDA_HOME ($("$EXP2_CUDA_HOME/bin/nvcc" --version | tail -n 1))"
else
    fail "CUDA toolkit missing at EXP2_CUDA_HOME=$EXP2_CUDA_HOME (expected bin/nvcc)"
    if nvcc_path="$(command -v nvcc 2>/dev/null)"; then
        warn "nvcc is on PATH at $nvcc_path; set EXP2_CUDA_HOME to its toolkit root"
    else
        warn "nvcc is not on login PATH; inspect available CUDA modules or installation paths"
    fi
    for candidate in /usr/local/cuda /usr/local/cuda-* "$HOME"/cuda/*; do
        [ -x "$candidate/bin/nvcc" ] && warn "candidate CUDA toolkit: $candidate"
    done
fi

if [ -x "$PY" ]; then
    pass "existing MACE venv Python=$PY"
    "$PY" - <<'PY'
from importlib.metadata import PackageNotFoundError, version
for name in (
    "torch", "mace-torch", "cuequivariance", "cuequivariance-torch",
    "cuequivariance-ops-cu13", "cuequivariance-ops-torch-cu13",
    "dynamis_state", "dynamis_integrator", "dynamis_model", "dynamis",
):
    try:
        print(f"  installed {name}=={version(name)}")
    except PackageNotFoundError:
        print(f"  pending   {name}")
PY
else
    warn "MACE venv not built yet: $VENV (expected before first successful build)"
fi
if command -v "python$EXP2_PYTHON" >/dev/null 2>&1; then
    pass "Python $EXP2_PYTHON available on PATH"
else
    warn "Python $EXP2_PYTHON not on PATH; uv may need to provide it during the build"
fi

for spec in "OFF24:$MACE_OFF24_FILE" "MPA:$MACE_MPA_FILE"; do
    name="${spec%%:*}"
    path="${spec#*:}"
    if [ -s "$path" ]; then
        pass "$name checkpoint=$path ($(du -h "$path" | cut -f1))"
    else
        fail "$name checkpoint missing or empty: $path"
    fi
done

printf 'Result: %s required check(s) failed.\n' "$failures"
if [ "$failures" -ne 0 ]; then
    printf 'Set overrides in %s/cluster.local.env and rerun this preflight.\n' "$EXP_DIR"
    exit 1
fi
printf 'Login-visible prerequisites pass; compute-node installation still needs its Slurm build job.\n'
