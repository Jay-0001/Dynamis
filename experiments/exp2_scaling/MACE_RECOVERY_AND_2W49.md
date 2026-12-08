# MACE OFF24 CH4/O2 recovery and 2W49 queue

Run from `~/Dynamis/experiments/exp2_scaling` on an Empire Beta login node, after
pulling `MACE-E2E-local-CUDA-snapshot`. The local CUDA environment, both MACE
checkpoints, and Zenodo datasets must already be present. Each cell is an
independent Slurm job. The launchers allocate four GPUs per node and use only
the requested `W` for one-node cells.

The common method is 10 warmup and 50 timed MD steps. The 4.10M CH4/O2 hero
uses 20 timed steps, matching the shared ORB experiment plan. CuEq and TF32-off
are enforced by the driver and launchers. The JSON records
`parity_gate=waived_for_performance`; do not use it as an accuracy result.

## CH4/O2 ORB-comparable recovery

The recovery submitter covers strong64k/32g (suspect outlier), strong1m/32g
(setup timeout), weak64k/16g (rank SIGSEGV), and hero4m/32g (feasibility gap).
The 2.05M/32g weak64k result already supplies a valid hero-equivalent point.
The 8K communication ladder is exploratory and does not hold up 2W49.

```bash
cd ~/Dynamis/experiments/exp2_scaling
bash scripts/submit_mace_ch4_recovery.sh --dry-run
bash scripts/submit_mace_ch4_recovery.sh --submit
```

The new tags end in `_r2` so they do not replace the first-pass JSONs. Set
`EXP2_MACE_RUN_SUFFIX=r3` for a further repeat. Results
go to `results_local_cuda/{strong,weak,hero}/<run_id>/result.json`. Inspect
`results/logs/mace-r2-*.{out,err}` and the per-rank timing files on Beta.
The 4.10M hero tests the same XYZ/GPU point as weak128k/32g; do not submit a
duplicate weak cell solely for feasibility.

## 2W49

`--submit` first reads both unstrained XYZ files and checks all their species
against OFF24 Medium on the login node. If OFF24 lacks an element, it checks
Medium MPA. It submits nothing if neither checkpoint covers both files. The
dry run shows the OFF24 command shape without reading checkpoints or XYZ data.
The strict parity check is waived for this performance-only campaign.

```bash
cd ~/Dynamis/experiments/exp2_scaling
bash scripts/submit_mace_2w49.sh --dry-run
bash scripts/submit_mace_2w49.sh --submit
```

To force a family, use `EXP2_MACE_FAMILY=off` or `EXP2_MACE_FAMILY=mp` before
the command. The submitter still checks both files. Set
`EXP2_MACE_RUN_SUFFIX=r2` for a repeat. Vacuum uses W=1,2,4,8,16,32;
solvated uses W=8,16,32. `--pbc auto` is the common driver default. Inspect
`results/logs/mace-*-strong_*` and
`results_local_cuda/strong/<run_id>/result.json` for status, fabric, CuEq,
temperature, and timings. A failed 8-GPU solvated point should trigger a
feasibility review before interpreting the strong-scaling baseline.

## Job failures

Launchers print their job ID and exit status. Every rank prints the last model
load, XYZ load, setup, feasibility, or timing stage it reached. The single-step
timeout remains 120 seconds. The previously timed-out 1.02M/32g setup gets
900 seconds and the unmeasured 4.10M/32g setup gets 1800 seconds. Other cells
retain 480 seconds. For a separate manual job, override the setup limit with:

```bash
EXP2_MACE_BUILD_TIMEOUT_S=900 scripts/sbatch_submit.sh --nodes=8 --time=03:00:00 \
  scripts/run_mace_multi_node.sbatch \
  "$PWD/../exp_datasets/zenodo/ch4_o2/ch4_1024002_splited.xyz" \
  strong strong1m_manual 10 50
```

Use that override only after checking the prior logs and stage messages.
Increasing a wall limit does not itself resolve a stalled rank.
