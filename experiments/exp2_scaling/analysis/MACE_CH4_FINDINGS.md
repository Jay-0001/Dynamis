# MACE OFF24 Medium CH4/O2 performance findings

Source: committed `result.json` rows on `MACE-E2E-local-CUDA-snapshot`, through
job 247005. [Scaling chart](mace_ch4_scaling.svg) can be regenerated with
`node experiments/exp2_scaling/analysis/plot_mace_ch4.js`.

## Coverage

The ORB-comparable core is **not fully closed**. The 256K strong ladder is valid
from 2–32 GPUs; the 1.02M ladder has 8/16 GPUs plus a successful 32-GPU
measurement from job 246452 on the same XYZ and settings, with a `weak32k`
tag. Weak 16K, 32K, and 64K atoms/GPU have full 1–32 GPU ladders (the 64K/16
cell is recovery job 246669). A 2.05M/32-GPU weak64K cell demonstrates a
MACE hero-size structure. The 64K strong/32-GPU point is unresolved: the
first pass yielded an anomalous 1.06 steps/s, r2 timed out at the feasibility
step, and r3 job 247005 recorded a rank-10 SIGSEGV before timing. The 8K
communication ladder and weak128K/32 remain outside this core.

## Performance

- 64K strong: 8.49, 15.16, 20.84, 22.03, 21.28 steps/s at 1, 2, 4, 8, 16
  GPUs. The eight-GPU speedup over one GPU is 2.59x; the curve plateaus at 8.
  The 32-GPU first-pass point is excluded from this inference.
- 256K strong: 4.17 to 21.47 steps/s from 2 to 32 GPUs: 5.15x speedup over
  16x GPUs, or 32.2% efficiency. Gains from 16 to 32 GPUs are small.
- 1.02M strong: 4.01, 7.38, 10.89 steps/s at 8, 16, 32 GPUs. The 32-GPU
  figure is job 246452, whose identical configuration carried the weak32k tag.
  End-to-end speedup is 2.72x over 4x GPUs, or 67.9% efficiency.
- Weak throughput retention at 32 GPUs: 16K/GPU 80.9%, 32K/GPU 68.7%,
  64K/GPU 80.6%. The 128K/GPU series reaches 16 GPUs but has no valid
  50-step 32-GPU endpoint.

## Reporting limits

The data support a performance-only scaling study with explicit exclusions.
They do not support an accuracy or physical-stability claim. Timings come from
one run per cell, commonly only 2–7 seconds for 50 steps, with no variance
estimate. The r3 SIGSEGV and r2 timeout indicate an unresolved 32-rank
reliability issue for 64K, not a demonstrated general 32-GPU memory limit.
Job 246452 completed at 32 GPUs on the 1.02M XYZ. Results report mean kinetic
temperatures around 653–671 K despite a nominal 300 K setting; investigate
input momenta and unit handling before interpreting the MD trajectory.

The 8,001-atom two-rank parity probe matched force and edge counts but failed
the strict energy check. The largest distributed-versus-reference *static*
energy difference in that probe is 1.1334059374 native MD energy units versus
the MACE calculator, about 117.47 eV total or 0.01468 eV/atom. The explicit
graph difference is 0.8391256748 native units. These are single-configuration
discrepancies, **not energy drift over simulation time**. The Langevin E2E
timing JSONs do not record an energy time series or a maximum trajectory drift.
