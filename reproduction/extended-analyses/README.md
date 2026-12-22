# Whole-domain, transfer, fixed-budget and cross-study analyses

Run offline verification or regeneration from the `reproduction/` directory:

```bash
python extended-analyses/reproduce.py check
python extended-analyses/reproduce.py all
python extended-analyses/reproduce.py fixed-budget
python extended-analyses/reproduce.py cross-study
```

`check` validates the bundled numerical tables in a few seconds without modifying files. `all` reruns all five pipelines sequentially with single-threaded BLAS (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) and verifies every output.

| Module | Summary | Primary outputs |
|---|---|---|
| `scn` | Mouse SCN whole-domain localization versus named-rival exclusion (Fig. 9a,b; Supplementary Note 10). | `scn/acceptance_curves.csv`, `scn/whole_domain.csv` |
| `liver` | Held-out animal validation in mouse liver across 36 training splits (Fig. 9c,d; Supplementary Note 10). | `liver/liver-summary.csv`, `liver/liver-folds.csv.gz`, `liver/liver-animal-tests.csv.gz` |
| `readout` | Held-out plate fluorescence prediction and sector geometry in RPE1 scEU-seq (Supplementary Note 9). | `readout/plate-phase.csv`, `readout/plate-geometry.csv`, `readout/sector-geometry.csv` |
| `fixed-budget` | Joint visit-time, allocation and curvature-transfer design (Supplementary Fig. 2; Supplementary Note 11). | `fixed-budget/rpe-folds.csv`, `fixed-budget/scn-designs.csv`, `fixed-budget/liver-summary.csv` |
| `cross-study` | Cross-study validation in two independent single-nucleus and whole-cell liver cohorts (Fig. 10; Supplementary Note 12). | `cross-study/study-results.csv`, `cross-study/library-predictions.csv` |

See `fixed-budget/README.md` and `cross-study/README.md` for dataset accessions, file checksums and protocol details.
