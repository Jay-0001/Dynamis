# MACE E2E final gap check

The CH4/O2 64K/32 GPU recovery job 246667 and 1.02M/32 GPU recovery job
246668 both reached the first feasibility step and then hit their Slurm wall
limits. Their `SIGTERM` messages are consequences of cancellation, not proof
of a MACE exception. The 4.10M/32 GPU hero job 246670 was still running when
these logs were reviewed. Do not duplicate it while active.

The original 1.02M XYZ at 32 GPUs already has a successful 10 warmup + 50
timed-step result: job 246452, tagged `weak32k`, 10.893 steps/s, OFF24 Medium,
CuEq, GPUDirect, and TF32 disabled. The study/tag labels do not change the
simulation. Use this result as the 32-GPU point in the 1.02M strong curve,
retaining its original tag in the provenance table.

The 64K/32 GPU first-pass result was an outlier, and its recovery job produced
no replacement measurement. A third attempt is a diagnostic choice, not a
routine gap fill. Inspect rank traces and the 246667 log before opting in.

The 2W49 vacuum and solvated 32-GPU jobs (246677, 246680) and ApoA1 32-GPU
job (246698) were submitted earlier. Their local Beta result directories may
exist even when not yet committed. The orchestrator checks those JSONs and
skips recorded results, including OOMs. If it finds logs without a JSON, it
holds the cell for manual `sacct` review instead of resubmitting.

From `~/Dynamis/experiments/exp2_scaling` on Beta:

```bash
bash scripts/submit_mace_final_gaps.sh --dry-run
bash scripts/submit_mace_final_gaps.sh --submit
```

The default submit only considers absent 32-GPU biological endpoints. To
submit a **single** CH4/O2 64K/32 GPU diagnostic attempt after reviewing the
failure, use:

```bash
bash scripts/submit_mace_final_gaps.sh --dry-run --ch4-diagnostic
bash scripts/submit_mace_final_gaps.sh --submit --ch4-diagnostic
```

The script uses a new `r3` tag. Set `EXP2_MACE_RUN_SUFFIX=r4` for a later
attempt so earlier results remain intact. No additional 1.02M/32 or 4.10M
hero job is submitted by this script.
