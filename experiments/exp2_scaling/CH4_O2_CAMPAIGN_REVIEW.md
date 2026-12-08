# MACE OFF24 Medium CH4/O2 performance campaign review

Source: `MACE-E2E-local-CUDA-snapshot` campaign at commit `8fbe058`, Slurm
jobs 246411–246456. This is a performance-only campaign: the 8,001-atom
local-CUDA parity test passed forces and edge counts but failed the strict
energy check. Do not use these runs as an accuracy claim.

## Inventory and provenance

- 46 distinct campaign jobs and Slurm log pairs; 39 `result.json` files.
- 37 results have `status=ok`; two have `status=timeout`; seven jobs wrote no
  result summary. Thus 37/46 are usable timing rows before outlier review.
- Every saved result identifies OFF24 Medium, CuEq 0.11.1, Torch 2.13.0+cu130,
  GPUDirect, float32 with TF32 off, 10 warmup steps, 50 timed steps, and
  `parity_gate=waived_for_performance`.
- The submission script passed `study=strong` even for `weak*` and `hero*`
  tags. Their raw summaries consequently live under `results_local_cuda/strong`
  and say `study=strong`. Interpret the tag and the XYZ/GPU ladder to recover
  intended study; preserve the raw JSON unchanged for provenance.
- Per-rank `timing_rank*.jsonl.gz` traces were not committed. The JSONs report
  `timings_dir=timings` for all 37 valid rows; the traces must be read on Beta
  to diagnose stage-specific outliers.
- Twenty-one of the 37 valid timed windows lasted under five seconds, and 29
  lasted under ten seconds. These first-pass 50-step measurements expose trends
  but are too short to establish stable final speedups without selected longer
  repeats. Mean reported kinetic temperatures are ~653–671 K despite a 300 K
  target; keep any physical interpretation separate from these performance data.

## Strong scaling

| Atoms | GPU cells and steps/s | Assessment |
|---|---|---|
| 8,001 | 1: 24.95; 2/4/8: no result; 16: setup timeout; 32: 21.79 | Communication-regime series incomplete. Jobs 246412–246414 hit their 30-minute Slurm limit; 246415 hit the driver's 480-second setup/feasibility timeout. |
| 63,999 | 1: 8.49; 2: 15.16; 4: 20.84; 8: 22.03; 16: 21.28; 32: 1.06 | Complete by status, but 32 GPU is a severe outlier (47.1 seconds for 50 steps versus ~2.3 seconds at 16 GPU). Treat it as suspect pending a trace review and rerun. Peak throughput is 2.59 times the one-GPU rate at eight GPUs. |
| 255,996 | 2: 4.17; 4: 7.88; 8: 14.12; 16: 20.37; 32: 21.47 | Complete across the feasible ladder. Speedup from two to 32 GPUs is 5.15 times, with diminishing gain after 16 GPUs. |
| 1,024,002 | 8: 4.01; 16: 7.38; 32: setup timeout | Eight to 16 GPUs gives 1.84 times throughput. Job 246430 timed out in the 480-second setup/feasibility phase; a 32-GPU weak32k job with the same XYZ/GPU count did succeed, so this does not establish a memory ceiling. |

## Weak scaling

| Atoms per GPU | Valid ladder | Throughput retention | Gap |
|---|---|---|---|
| ~16K | 1, 2, 4, 8, 16, 32 GPUs | 24.19 to 19.58 steps/s, 80.9% at 32 GPUs | None. |
| ~32K | 1, 2, 4, 8, 16, 32 GPUs | 15.85 to 10.89 steps/s, 68.7% at 32 GPUs | None. |
| ~64K | 1, 2, 4, 8, 32 GPUs | 8.48 to 6.84 steps/s, 80.7% at 32 GPUs | 16-GPU job 246449 failed after a rank SIGSEGV; the subsequent rendezvous errors are secondary. |
| ~128K | 1, 2, 4, 8, 16 GPUs | 4.33 to 3.46 steps/s, 79.9% at 16 GPUs | 32-GPU job 246454 reached its two-hour Slurm limit without a result. |

Weak-scaling point sizes follow the available CH4/O2 ladder, so their atoms
per GPU are approximate. The 128K/GPU series demonstrates that ~116 GB peak
allocated GPU memory per rank can complete at 16 GPUs. The 32-GPU failure is
not sufficient evidence of an OOM.

## Large cells and missing results

The 2.05M/32-GPU (`246455`) and 4.10M/32-GPU (`246456`) hero jobs reached the
two-hour Slurm limit without `result.json`. The same 2.05M XYZ at 32 GPUs
completed as the weak64k cell (`246453`, 6.84 steps/s), so the 2.05M hero
failure is not a demonstrated size limit. The 4.10M/32-GPU weak128k job also
timed out, leaving 4.10M unmeasured.

The seven jobs without JSON are: 246412, 246413, 246414 (8K strong, 2/4/8
GPUs), 246449 (weak64k/16 GPU SIGSEGV), 246454 (weak128k/32 GPU wall limit),
246455 (2.05M hero wall limit), and 246456 (4.10M hero wall limit). Driver
timeouts with JSON are 246415 (8K/16 GPU) and 246430 (1.02M/32 GPU).

## Comparison with the ORB CH4/O2 plan

The shared `EXPERIMENT_PLAN.md` calls for 64K, 256K, and 1.02M strong scaling;
weak scaling at a fitting per-GPU density; and a largest-feasible 32-GPU hero.
This campaign attempted all three strong systems and four weak densities,
covering more weak-scaling regimes than the ORB 64K/128K headline. The 64K and
256K strong ladders and 16K/32K weak ladders are complete by status. The 8K
communication-regime extension, 1.02M/32-GPU strong point, weak64k/16-GPU,
weak128k/32-GPU, and 4.10M hero remain unvalidated. The 10M ORB hero was
deliberately omitted for MACE; 4.10M/32-GPU did not finish, whereas 2.05M/32
GPU is represented by a valid weak-scaling cell.

Priority follow-up: rerun the 64K/32-GPU outlier with rank traces available,
then rerun the missing strong and weak cells one at a time. Inspect a timed
trace or rank stack before increasing wall limits for the jobs that made no
progress for 30 minutes to two hours. Keep distinct tags so reruns do not
overwrite the original result JSONs. For final scaling curves, repeat selected
fast cells with enough timed steps to capture at least tens of seconds, using
the same step count within each strong-scaling series.
