# Achievable rival exclusion (Supplementary Note 2)

How close can any procedure come to the Theorem 2 cap, and how many cells does a
usable confidence set need? Setting of main-text Fig. 3: lambda = 1, epsilon = 0.20,
a = 1, 8,000 cells per visit unless stated, Omega = [-pi, pi], truth 3pi/4 (phase
0.23), rival -pi/4 (h = pi), size 0.05, the 88 simulated three-visit schedules.

Run from this directory (Python 3.12/3.13 with numpy, scipy, matplotlib; set
`OPENBLAS_NUM_THREADS=1`).

```sh
python selftest.py           # schedule reconstruction, max-finder precision, invariance, timing
python plr.py                # PLR set: calibration (200,000 null draws) and 4,000 experiments per schedule (~35 min, 4 processes)
python plr.py --plugin       # plug-in radial parameters, oracle and parametric-bootstrap calibration (8 schedules)
python maximin.py            # maximin (Hunt-Stein) power per schedule (~2 min)
python cell_counts.py        # cells per visit for 80% / 90% exclusion, two named schedules (~30 min)
python cell_counts.py --refine-maximin   # maximin rows again with 500,000 / 200,000 draws (replaces them)
python gap_decomposition.py  # merged table and KL needed for 80% / 90% by procedure
python benchmark_sets.py     # PLR sets on the four-visit benchmark draws (damping 0.9, 1,600 cells)
python plot_achievability.py # fig-achievability.pdf / .png
python write_tables.py       # si-table.tex, si-table-benchmark.tex, results/key-numbers.csv
python check_achievability.py
```

`results/cell-counts-first-run.csv` and `cell-count-curves-first-run.csv` keep the
maximin rows of the first run (100,000 / 20,000 draws). For the near-aliased schedule that
run placed the maximin count 2% below the exact closest-law count, which theory rules out;
the refined run (2,267,383 against 2,260,916) confirms that this was Monte Carlo error.

| File | Content |
| --- | --- |
| `common.py` | model, exact Bartlett draws (also with common random numbers), PLR statistic, invariant likelihood ratio |
| `results/plr-validation.csv` | per schedule: critical value (with order-statistic interval), coverage, exclusion, joint event, invariance check |
| `results/plr-plugin.csv` | plug-in variant: coverage and joint event under two calibrations |
| `results/maximin-power.csv` | per schedule: critical value, power and Monte Carlo size of the most powerful invariant test; Monte Carlo closest-law power for the named schedules |
| `results/gap-decomposition.csv` | per schedule: cap, closest-law power, maximin, PLR, gated and unordered projection sets |
| `results/kl-for-80.csv` | closest-law KL at which each procedure reaches 80% / 90% exclusion (isotonic fit, bootstrap over schedules) |
| `results/cell-count-curves.csv`, `results/cell-counts.csv` | exclusion against cells per visit and the counts for 80% / 90% |
| `si-note.tex`, `new-refs.bib` | Supplementary subsection and new references |

Seeds: PLR 20261201 (child streams per schedule), maximin 20261202, cell counts
20261203, bootstrap 20261204; the schedules come from 20261125 as in `validate_pps.py`.
The PLR statistic is maximized over the lattice of 4,097 offsets |d| <= 2W plus one
exactly evaluated parabolic vertex at each of the four largest interior local maxima;
the same routine is used in calibration and in application, so the calibration is exact
for the statistic as computed (Proposition, `si-note.tex`).
