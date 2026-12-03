# RPE1 single-cell sequencing: what a transcriptomic snapshot carries about progression rate

This folder holds a Supplementary analysis (`si-note.tex`; main-text figure label `fig:sequencing`; Supplementary figure label `fig:seq-rpe1`).
It links public scEU-seq data of RPE1-FUCCI cells (GEO GSE128365; Battich et al. 2020) to the
live-imaged RPE1 FUCCI cycles of the paper (Leger et al., Zenodo 10.5281/zenodo.14987478). Two questions:
how much does a destructive sequencing snapshot of a synchronized cohort tell about its rotation rate,
and how many sequenced cells does a collection schedule need?

## Run order

The scripts need Python 3.13 with NumPy, SciPy, pandas, numba and Matplotlib. Run them with single-threaded BLAS
(`export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`) and in isolated mode (`python -I`).
In isolated mode the current folder is not on the import path, so each script adds its own folder to `sys.path`.

| Step | Script | Reads | Writes | Time |
| --- | --- | --- | --- | --- |
| 0 | `fetch.py` | Five GEO inputs, verified against the shipped `data-checksums.csv` | `data/` | 1-3 min |
| 1 | `prepare.py` | `data/` and the frozen `derived/cell-cycle-genes.csv` | `derived/cells.csv.gz`, `derived/cc-counts.csv.gz`, `results/qc-summary.csv` | 1 min |
| 2 | `cycle_coordinate.py` | `derived/`, live-imaging labels | `derived/cycle-coordinates.csv.gz`, `derived/live-durations.csv.gz`, `results/cycle-coordinate-checks.csv` | seconds |
| 3 | `plane.py` | `derived/` | `derived/plane-coordinates.csv.gz`, `results/plane-*.csv` | 10 s |
| 4 | `avatars.py` | `derived/`, live-imaging labels | `results/avatar-summary.csv`, `results/avatar-profiles.csv`, `results/predictions.csv`, `results/cells-needed.csv` | 4 min |
| 5 | `replays.py` | as step 4, `results/predictions.csv` | `results/replays.csv`, `results/replay-trials-expression.csv.gz` | 2 min |
| 6 | `summarize.py` | `results/` | `results/key-numbers.md`, `tables/si-table-*.tex` | seconds |
| 7 | `figures.py` | `results/`, `derived/` | `figures/seq-rpe1.pdf` (Supplementary figure), `figures/seq-rpe1-row.pdf` (proposed main-figure row) | seconds |
| check | `check_seq_rpe1.py` | `derived/`, `results/` | assertions only | 5 s |

Steps 2-7 and the check run offline. They need only `derived/` (about 0.7 MB) and the live-imaging labels already in the code bundle.
`data/` is needed only for steps 0-1 and should not be bundled.

The HGNC table is a living file, so a later download may differ from the copy used here.
The symbol-to-Ensembl mapping actually used is frozen in `derived/cell-cycle-genes.csv`.

Two modules hold shared code:
- `seqcommon.py`: the label-free plane, circular statistics, cycle coordinates and weighted moments.
- `avatar_core.py`: the avatars, that is, sequenced stand-ins for live-imaged cells. It covers nearest-coordinate matching, dense cohorts, the no-reuse matcher for destructive collections and the Gaussian law of snapshot moments.

## Main choices

The following choices were fixed before inspecting the cell-cycle structure:
- **Expression:** total UMI (labeled + unlabeled, spliced + unspliced).
- **Cells:** all 5,422 deposited cells.
- **Genes:** the Tirosh et al. (2016) S and G2/M genes, 94 of 97 present.
- **Live tracks:** split into pilot 20%, gold standard 30% and destructive 50% by hashed identifier, as in Supplementary Note 5.
- **Rivals:** ±60 deg/h.
- **Windows:** 0.5-6.5 h and 6.5-12.5 h after division.

Three choices came out of the analysis itself. Each is documented in `si-note.tex`:
- **Pulse plates only for calibration.** The chase plates are enriched for G1 cells, so only pulse-labeled plates calibrate the steady-state cycle fraction.
- **Plane orientation.** The archive's RFP channel rises at G1/S and its GFP channel rises during G1. RFP is therefore placed on x and GFP on y.
- **Tolerance-aware planning.** The planned schedule is chosen under the pilot-declared tolerance, because with untouched Wald arcs the truth is lost as n grows.

## Main results

All results are in `results/key-numbers.md`.
- **Expression plane.** The transcriptome-only plane turns once per cycle along the FUCCI order (349 deg). The Fisher-Lee r is 0.54 [0.53, 0.55], with the same value on a held-out half.
- **Information per cell.** Over 0.5-6.5 h after division a sequenced cell's expression-plane coordinate carries angular information of the same order as a live-imaged FUCCI cell: median 2.50 vs 1.36 per cell.
- **Schedules.** Destructive sequenced collections reproduce the paper's schedule logic:
  - equal spacing and the 2 h 35 min schedule never exclude both ±60 deg/h rivals;
  - planned and quarter-turn schedules do so in 84-100% of replays with 50-200 cells per collection;
  - 25 or fewer sequenced cells per collection suffice for the planned schedule (89 for live FUCCI).
- **Size limit.** The archive supports faithful no-reuse collections up to about 200 cells. Beyond that, the matched cells drift from the requested early-G1 ages.
