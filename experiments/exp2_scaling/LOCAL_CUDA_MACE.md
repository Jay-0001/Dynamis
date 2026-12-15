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

## Performance-only CH4/O2 campaign

The 8,001-atom local-CUDA probe matched forces and edge counts but failed the
strict energy check by 0.8391 MD energy units (~1.05e-5 relative). The campaign
therefore waives parity as a launch gate for performance measurements and records
`metrics.parity_gate=waived_for_performance` in each result. These timings do not
establish force/energy accuracy. Keep the same branch and venv for every cell.

To compare OFF24 Medium and Medium MPA under the same conditions, submit four
independent two-rank CuEq probes: the built-in 12-atom system and the same
8,001-atom CH4/O2 XYZ for each checkpoint. TF32 is disabled in all four jobs.
The default diagnostic mode saves `reference.json` and `distributed.json` even
when strict energy parity fails, and prints the measured classification. A
diagnostic job completing successfully means the comparison ran; inspect its
`mismatch_classification` before treating parity as passed. `--strict` restores
the existing nonzero exit on a mismatch.

```bash
cd ~/Dynamis/experiments/exp2_scaling
bash scripts/submit_mace_parity_matrix.sh --dry-run
bash scripts/submit_mace_parity_matrix.sh --submit
# Or: bash scripts/submit_mace_parity_matrix.sh --submit --strict
```

Each job writes to `results_local_cuda/probes/mace_<family>_<jobid>/` and has
separate Slurm logs in `results/logs/mace-parity-<family>-<case>_<jobid>.*`.

`submit_mace_ch4_campaign.sh` submits 46 independent jobs: strong 8K/64K/256K/
1.02M, four weak-scaling ladders (16K, 32K, 64K, 128K per GPU), and 2.05M/
4.10M 32-GPU large cells. It excludes the 10M ORB-only hero. Wall limits are
30 minutes for strong 8K, 45 minutes for strong 64K and weak 16K, 90 minutes
for strong 256K and weak 32K/64K, and two hours for strong 1M, weak 128K,
and large cells. Each cell uses 10 warmup and 50 timed MD steps.

```bash
cd ~/Dynamis/experiments/exp2_scaling
bash scripts/submit_mace_ch4_campaign.sh --dry-run
bash scripts/submit_mace_ch4_campaign.sh --submit
```

The script checks that all required XYZs and the local-CUDA venv exist before
submitting anything. Each job writes `results_local_cuda/strong/<run_id>/result.json`
and `timings/timing_rank*.jsonl.gz`; Slurm logs go to `results/logs`. A repeated
run with the same model, atom count, GPU count, study, and tag overwrites its
`result.json`, so use a different tag for any rerun.
