# MACE 2W49 and ApoA1 end-to-end performance findings

Source: committed `result.json` rows through jobs 246698. Rebuild the
[standalone chart](mace_biomolecule_scaling.svg) with
`node experiments/exp2_scaling/analysis/plot_mace_biomolecules.js`.

## Coverage versus the shared experiment plan

The MACE campaign covers both planned, unstrained 2W49 structures and the
planned ApoA1 structure through 32 GPUs, using the smallest feasible measured
GPU count as each strong-scaling baseline. This satisfies the *system and GPU
ladder* in `EXPERIMENT_PLAN.md`: 2W49 vacuum at W=2–32 (W=1 OOM), 2W49
solvated at W=16–32 (W=8 OOM), and ApoA1 at W=1–32. All 2W49 results use
Medium MPA, since solvated 2W49 contains Na unsupported by OFF24; ApoA1 uses
OFF24 Medium. The plan still lists ORB's own 2W49/ApoA1 measurements as to do,
so these MACE runs do not yet constitute a direct measured ORB comparison.

## Scaling results

- 2W49 vacuum (138,136 atoms, MPA): W=2/4/8/16/32 gives
  4.11/7.23/12.34/19.12/19.19 steps/s. W=32 is 4.67x the feasible W=2
  baseline, with essentially no gain over W=16. W=1 recorded a genuine CUDA
  OOM, rather than a missing timing.
- 2W49 solvated (1,148,835 atoms, MPA): W=16/32 gives 2.94/5.40 steps/s,
  a 1.84x speedup and 91.8% efficiency for doubling GPUs. W=8 OOMed, so
  W=16 is the feasible measured baseline.
- ApoA1 (92,224 atoms, OFF24): W=1/2/4/8/16/32 gives
  3.34/6.26/11.31/19.05/21.08/21.20 steps/s. W=32 is 6.35x the W=1
  rate, with negligible gain beyond W=16.

## Limits for publication

These support a clearly labeled performance-only integration result, not a
claim of molecular accuracy or stable physical trajectories. The 32-GPU JSONs
are `status=ok`, but their `timings/timing_rank*.jsonl.gz` files were not in
the result commit; collect them from Beta to preserve the timing breakdown.
Each cell has one run and only 50 timed steps. The fast high-GPU windows last
about 2.4–2.6 seconds, so no run-to-run variability is known. Apparent
plateaus on 2W49 vacuum and ApoA1 should be replicated before reporting a
precise saturation threshold. Mean final kinetic temperatures are around
219 K (vacuum 2W49), 339 K (solvated 2W49), and 210–213 K (ApoA1) despite a
300 K target. Investigate initialization and thermostat/temperature units
before physical interpretation. MPA's broad element coverage alone does not
validate it as an accurate biomolecular potential.

For CH4/O2, see [MACE_CH4_FINDINGS.md](MACE_CH4_FINDINGS.md). The 8,001-atom
static parity probe showed a maximum distributed-versus-calculator energy
*difference* of 1.1334059374 native MD units (about 117.47 eV total or
0.01468 eV/atom). No energy time series was captured by the E2E timing runs,
so maximum **trajectory energy drift is unknown**.
