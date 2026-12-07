# MACE E2E with a user-owned CUDA toolkit

This branch uses `$HOME/cuda/13.0.3` and keeps the host build in
`~/Dynamis/.venv-mace-exp2-local-cuda`. The container campaign uses
`~/Dynamis/.venv-mace-exp2`; neither build overwrites the other. The CUDA
toolkit lives outside Git and is shared by both branches, but the container
jobs use `/usr/local/cuda` inside their image.
Local parity and timing artifacts default to `experiments/exp2_scaling/results_local_cuda`,
separate from the container campaign's `results` tree. Slurm stdout/stderr
still go to the shared `results/logs` directory under the submission wrapper.

Install the SBSA toolkit separately, then check it on the login node:

```bash
cd ~/Dynamis
bash experiments/exp2_scaling/scripts/preflight_mace_build.sh
```

The build must run on an allocated compute node. It uses the host toolkit and
does not use Pyxis. Cache OFF24 and MPA checkpoints before submission.

```bash
cd ~/Dynamis
bash experiments/exp2_scaling/scripts/cache_mace_checkpoints.sh
cd experiments/exp2_scaling
scripts/sbatch_submit.sh --job-name=mace-local-env-build --time=02:00:00 \
    scripts/build_mace_env.sbatch
```

Check `results/logs/mace-local-env-build_<jobid>.out` and `.err`. Confirm the
reported venv ends in `.venv-mace-exp2-local-cuda`, Torch is `2.13.0+cu130`,
and CUDA is `13.0`. Build success does not establish parity; rerun the strict
OFF24 parity gate with this venv before any local-CUDA E2E timing. The local
result directory is separate by default; use distinct tags for clarity.
