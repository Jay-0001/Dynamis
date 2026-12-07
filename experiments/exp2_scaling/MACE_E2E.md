# MACE CuEq E2E on Empire Beta

Run these commands from the fork checkout on Beta. This campaign uses the
current shared exchanger and the same `bench_common.py` timing format as ORB.
The branch is `Primary-E2E-MACE`. Every `sbatch` below launches one cell.
MACE parity and scaling jobs use the same 25.08 Pyxis image as the successful
build; the venv, checkpoints, datasets, and results are accessed through the
home-directory mount. Do not run that venv on the login node.

## Container compatibility probe

The earlier MACE Beta jobs used NVIDIA Pyxis containers. Probe one image per
allocation. The probe is read-only and
reports ARM64, Python, Torch, CUDA, `nvcc`, and installed CuEq versions. It
does not install packages or create a venv. The 25.08 image is the previously
used baseline; 26.06 ships a Torch 2.13 development build but uses CUDA 13.3.
Both images were confirmed on Beta. The 25.08 image has ARM64, Python 3.12,
GPU access, and a CUDA 13.0 toolkit. Its bundled Torch 2.8 is superseded in
an isolated venv by the campaign's exact Torch 2.13.0/cu130 wheel. The 26.06
image has a CUDA 13.3 toolkit and is not the build base for this campaign.

```bash
cd ~/Dynamis/experiments/exp2_scaling
scripts/sbatch_submit.sh --test --time=00:30:00 --job-name=mace-image-2508 \
    scripts/probe_mace_container.sbatch nvcr.io#nvidia/pytorch:25.08-py3
scripts/sbatch_submit.sh --test --time=00:30:00 --job-name=mace-image-2606 \
    scripts/probe_mace_container.sbatch nvcr.io#nvidia/pytorch:26.06-py3
```

Inspect `results/logs/mace-image-*.out` and `.err` for subsequent image checks.

## Build once after syncing this branch

The old MACE venv contains native Dynamis extensions from an earlier adapter.
The current exchanger and state packages have changed, so build a separate
Python 3.12 / Torch CUDA 13 environment for this checkout. Download the two
checkpoint files on the login node; this step does not compile anything.
Submit the environment build through the shared Slurm wrapper so all package
installation and native compilation run inside `nvcr.io#nvidia/pytorch:25.08-py3`
on an allocated Beta compute node. The build mounts your home directory, so
the venv and cached checkpoints persist after the job ends.
The build script refuses to run without `SLURM_JOB_ID`. GPU kernels still need
an allocated Beta node to validate.

```bash
cd ~/Dynamis
git switch Primary-E2E-MACE
bash experiments/exp2_scaling/scripts/cache_mace_checkpoints.sh
cd experiments/exp2_scaling
scripts/sbatch_submit.sh --job-name=mace-env-build --time=02:00:00 \
    scripts/build_mace_env.sbatch
```

Wait for the build job to pass before queuing parity probes. Set
`EXP2_ACCOUNT` or `EXP2_MACE_VENV` before submission if your
Beta paths differ from `cluster.env`. The build uses `/usr/local/cuda` from
the image, so no host CUDA toolkit is required. Keep the resulting environment for all
cells in this campaign; rebuild after changes to the C++ extensions or their
Python interfaces.

The old login-node preflight checks host CUDA and is not applicable to this
container build. Confirm `uv` and the two checkpoint files on the login node;
the build job validates the image toolkit and pinned Torch on the compute node.

If the build log says `uv not found`, check `command -v uv` and
`ls -l "$HOME/.local/bin/uv"` on the login node. The common `cluster.env`
uses a PATH-visible `uv` first, then `$HOME/.local/bin/uv`. If it is installed
elsewhere, set `EXP2_UV=/absolute/path/to/uv` in `cluster.local.env` before
resubmitting. If neither check finds `uv`, install it in your home directory
before submitting another build job.

## Datasets and checkpoint

The exact `ch4_8001_splited.xyz` ladder is supplied by the Zenodo `ch4_o2`
archive. The local `03_generate_ch4.py` generator instead writes names such as
`ch4_8k_splited.xyz`; it is a separate baseline and does not create the path
used below. Obtain the archive on the login node (no GPU allocation), or copy
the existing shared files into the same layout:

```bash
cd ~/Dynamis
bash experiments/exp_datasets/scripts/download_zenodo.sh ch4_o2 2w49
# Alternative to downloading ch4_o2 again when the shared Beta copy is available:
# mkdir -p experiments/exp_datasets/zenodo/ch4_o2
# cp -a /projects/bcpt/distnnp/data/ch4_o2/. experiments/exp_datasets/zenodo/ch4_o2/
# cmp /projects/bcpt/distnnp/data/ch4_o2/ch4_8001_splited.xyz \
#     experiments/exp_datasets/zenodo/ch4_o2/ch4_8001_splited.xyz
export EXP2_DATASETS_ROOT="$PWD/experiments/exp_datasets/zenodo"
export CH4_8K="$EXP2_DATASETS_ROOT/ch4_o2/ch4_8001_splited.xyz"
export CH4_32K="$EXP2_DATASETS_ROOT/ch4_o2/ch4_32004_splited.xyz"
export CH4_64K="$EXP2_DATASETS_ROOT/ch4_o2/ch4_63999_splited.xyz"
export W49_VAC="$EXP2_DATASETS_ROOT/2w49/2w49_vacuum_openmm.xyz"
export W49_SOL="$EXP2_DATASETS_ROOT/2w49/2w49_solvated_openmm.xyz"
for xyz in "$CH4_8K" "$CH4_32K" "$CH4_64K" "$W49_VAC" "$W49_SOL"; do
    test -s "$xyz" || { echo "Missing XYZ: $xyz" >&2; exit 1; }
done
head -n 2 "$CH4_8K"
sha256sum "$CH4_8K" "$W49_VAC" "$W49_SOL"
```

Check all species in each full XYZ on the login node. The preflight also makes
a 512-atom representative parity input under `results/probes`; it does not
alter the production XYZ. The full 2W49 files are too large for a monolithic
single-GPU parity reference. Run OFF24 first for each file:

```bash
export MACE_OFF24_FILE="$HOME/.cache/mace/MACE-OFF24_medium.model"
export MACE_MPA_FILE="$HOME/.cache/mace/mace-mpa-0-medium.model"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export W49_VAC_PROBE="$PWD/experiments/exp2_scaling/results/probes/2w49_vacuum_512.xyz"
export W49_SOL_PROBE="$PWD/experiments/exp2_scaling/results/probes/2w49_solvated_512.xyz"
cd experiments/exp2_scaling
scripts/sbatch_submit.sh --test --job-name=mace-off24-2w49-vac-xyz \
    scripts/preflight_mace_xyz.sbatch "$W49_VAC" "$W49_VAC_PROBE"
scripts/sbatch_submit.sh --test --job-name=mace-off24-2w49-sol-xyz \
    scripts/preflight_mace_xyz.sbatch "$W49_SOL" "$W49_SOL_PROBE"
```

If OFF24 lacks a species, rerun that file's preflight with `--model-family mp
--model "$MACE_MPA_FILE"`, then use `EXP2_MACE_FAMILY=mp` for its parity and timing
jobs. If neither model can run it, hold that file. Do not run the strained
2W49 XYZ.

```bash
export EXP2_MACE_FAMILY=mp
scripts/sbatch_submit.sh --test --job-name=mace-mpa-2w49-vac-xyz \
    scripts/preflight_mace_xyz.sbatch "$W49_VAC" "$W49_VAC_PROBE"
unset EXP2_MACE_FAMILY
```

## Strict launch gate

These parity jobs compare a standalone CuEq reference with two distributed
ranks under the same no-TF32 policy. They exit nonzero when either energy or
force fails the existing `atol=rtol=1e-5` check. Inspect the JSON and logs;
pause all production timing for a failing checkpoint until parity is repaired.

```bash
cd ~/Dynamis/experiments/exp2_scaling
scripts/sbatch_submit.sh --test --job-name=mace-off24-parity \
    scripts/probe_mace_gate.sbatch builtin
scripts/sbatch_submit.sh --test --job-name=mace-off24-ch4-parity \
    scripts/probe_mace_gate.sbatch "$CH4_8K"
```

For a 2W49 file that passes OFF24 species validation, submit its small
representative parity input. For Medium MPA fallback, export the family first
and submit the sample generated by the MPA preflight:

```bash
scripts/sbatch_submit.sh --test --job-name=mace-off24-2w49-parity \
    scripts/probe_mace_gate.sbatch "$W49_VAC_PROBE"
export EXP2_MACE_FAMILY=mp
scripts/sbatch_submit.sh --test --job-name=mace-mpa-2w49-parity \
    scripts/probe_mace_gate.sbatch "$W49_VAC_PROBE"
unset EXP2_MACE_FAMILY
```

Apply the same gate separately to the solvated 2W49 file and its chosen model.
The preflight reports parameter/buffer placement and executes an actual CuEq
force call; check that CuEq kernel imports and the run complete without a
fallback warning. Model loading must use the cached checkpoint so compute
nodes do not depend on external downloads.

## HBM and Fabric probes after parity passes

The first three cells find a feasible one-GPU size. Allocate all four GPUs per
Beta node as required; the active rank count is the second argument. These are
short feasibility cells, not production timings:

```bash
scripts/sbatch_submit.sh --test --job-name=mace-off24-8k-1g \
    scripts/run_mace_single_node.sbatch "$CH4_8K" 1 strong probe8k 1 2
scripts/sbatch_submit.sh --test --job-name=mace-off24-32k-1g \
    scripts/run_mace_single_node.sbatch "$CH4_32K" 1 strong probe32k 1 2
scripts/sbatch_submit.sh --test --job-name=mace-off24-64k-1g \
    scripts/run_mace_single_node.sbatch "$CH4_64K" 1 strong probe64k 1 2
```

After finding a viable size, confirm two-rank behavior and then two-node
Fabric use. A two-node allocation runs eight ranks:

```bash
scripts/sbatch_submit.sh --test --job-name=mace-off24-8k-2g \
    scripts/run_mace_single_node.sbatch "$CH4_8K" 2 strong probe2g 1 2
scripts/sbatch_submit.sh --test --nodes=2 --job-name=mace-off24-fabric \
    scripts/run_mace_multi_node.sbatch "$CH4_8K" strong probe8g 1 2
```

Read `results/strong/*/result.json` for `status`, `use_fabric`, peak memory,
CuEq and TF32 metadata. A production cell uses 10 warmup and 50 timed steps:

```bash
scripts/sbatch_submit.sh --job-name=mace-off24-strong32k-1g \
    scripts/run_mace_single_node.sbatch "$CH4_32K" 1 strong strong32k 10 50
```

Submit every other GPU count and XYZ as its own command after its memory and
parity gates pass. Use `--nodes=2`, `4`, or `8` with the multi-node script for
8, 16, or 32 ranks. Each successful run writes
`results/<study>/<run_id>/{result.json,timings/timing_rank*.jsonl.gz}`.
