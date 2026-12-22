# Base four-visit Gaussian simulation utilities

This directory provides the base four-visit Ornstein--Uhlenbeck lattice simulation module (`benchmark.py`) and reference schedule tables (`results/selected-schedules.csv`, `results/performance.csv`) extended by `design-benchmark/` (Main Fig. 4 and Supplementary Note 5) and `achievability/benchmark_sets.py` (Supplementary Note 4).

The main confirmatory benchmark comparing PPS-risk, relaxation-robust PPS-risk, cell allocation, PowerCHORD, geometric spacing, unweighted spectral windows and equal spacing across all nine budget--relaxation regimes lives in `design-benchmark/`.

To rerun the base module independently from `reproduction/` using the package environment in `reproduction/requirements.txt`:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python schedule-benchmark/benchmark.py
```
