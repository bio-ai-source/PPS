# RPE1 single-cell sequencing: what a transcriptomic snapshot carries about progression rate

This analysis links public scEU-seq data of RPE1-FUCCI cells (GEO GSE128365; Battich et al. 2020) to the
live-imaged RPE1 FUCCI cycles of the paper (Leger et al., Zenodo 10.5281/zenodo.14987478). Two questions:
how much does a destructive sequencing snapshot of a synchronized cohort tell about its rotation rate,
and how many sequenced cells does a collection schedule need?

## Run order

The scripts need Python 3.13 with NumPy, SciPy, pandas and Matplotlib. The pinned Numba package accelerates repeated matching and model fits. Without Numba, these calculations fall back to the same Python functions. Run them with single-threaded BLAS
(`export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`) and in isolated mode (`python -I`).
In isolated mode the current folder is not on the import path, so each script adds its own folder to `sys.path`.

| Step | Script | Reads | Writes | Time |
| --- | --- | --- | --- | --- |
| 0 | `fetch.py` | GEO, HGNC, Seurat/scanpy vignette archive | `data/` (not bundled), verified against the archived manifest | 1-3 min |
| 1 | `prepare.py` | `data/` | `derived/cells.csv.gz`, `derived/cc-counts.csv.gz`, `derived/cell-cycle-genes.csv`, `results/qc-summary.csv` | 1 min |
| 2 | `cycle_coordinate.py` | `derived/`, live-imaging labels | `derived/cycle-coordinates.csv.gz`, `derived/live-durations.csv.gz`, `results/cycle-coordinate-checks.csv` | seconds |
| 3 | `plane.py` | `derived/` | `derived/plane-coordinates.csv.gz`, `results/plane-*.csv` | 10 s |
| 4 | `avatars.py` | `derived/`, live-imaging labels | `results/avatar-summary.csv`, `results/avatar-profiles.csv`, `results/predictions.csv`, `results/cells-needed.csv` | 4 min |
| 5 | `replays.py` | as step 4, `results/predictions.csv` | `results/replays.csv`, `results/replay-trials-expression.csv.gz` | 2 min |
| 6 | `summarize.py` | `results/` | `results/key-numbers.md`, `tables/si-table-*.tex` | seconds |
| 7 | `figures.py` | `results/`, `derived/` | `figures/seq-rpe1.pdf`, `figures/seq-rpe1-row.pdf` (panel helpers imported by `figures-main/plot_fig8_sequencing.py` for Fig. 8e–g) | seconds |
| check | `check_seq_rpe1.py` | `derived/`, `results/` | assertions only | 5 s |

Steps 2-7 and the check run offline. They need only `derived/` (about 0.7 MB) and the live-imaging labels in [`rpe1-reproduction/labels/`](../rpe1-reproduction/labels/).
Steps 0 and 1 use the upstream sequencing downloads.

The HGNC table is a living file, so a later download may differ from the copy used here.
The symbol-to-Ensembl mapping actually used is frozen in `derived/cell-cycle-genes.csv`.

Two modules hold shared code:
- `seqcommon.py`: the label-free plane, circular statistics, cycle coordinates and weighted moments.
- `avatar_core.py`: the avatars, that is, sequenced stand-ins for live-imaged cells. It covers nearest-coordinate matching, dense cohorts, the no-reuse matcher for destructive collections and the Gaussian law of snapshot moments.

## Protocol summary

- **Expression:** total UMI (labeled + unlabeled, spliced + unspliced) across all 5,422 deposited cells.
- **Genes:** the Tirosh et al. (2016) S and G2/M cell-cycle genes (94 of 97 present in the deposited matrix).
- **Live tracks:** partitioned into pilot (20%), dense reference (30%) and destructive evaluation (50%) pools by hashed identifier, as in Supplementary Note 6.
- **Calibration and orientation:** unenriched pulse-labeled cells calibrate the steady-state cycle fraction $\tau = -\log_2(1-u/2)$ (chase group is enriched early in the cell cycle). Fluorescence orientation places archived RFP on $x$ and GFP on $y$, with the 30% RFP-rise landmark serving as an empirical anchor.
- **Rivals and windows:** $\pm60^\circ\,\mathrm{h}^{-1}$ over 0.5–6.5 h and 6.5–12.5 h after division, using pilot-declared angular tolerance to account for cell-cycle trajectory curvature.

Detailed outputs are in `results/`. Model-based information and rate estimates use matched sequencing cells and live-imaging reference ages.
