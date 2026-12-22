# External covariance-axis check in U2OS cells

A second public dataset contains 25 cell-cycle trajectories of human U2OS cells, recorded every 10 minutes. Two nonoverlapping subsets gave dense covariance-axis slopes of −8.74 and −8.06 degrees per hour in the first six hours after telophase, and 82% of the full-cohort slope remained after the covariance between PCNA-annotated phases was removed. With 25 cells the archive is used for these descriptive comparisons only.

## Input and reproduction

Run from this directory with Python 3 and NumPy installed.

```sh
python check_u2os.py
```

The script downloads the public Cell Cycle Browser bundle, reads `datasets.zip/u2os_cdt1_gemenin.csv`, verifies SHA-256 `8f8ec4b6a9232b147f1fd5abfd7c591a0a96af100ffa3b7d2bccb616020dda6d` on the inner CSV, and writes four tables to `results/`. If a local unmodified copy is available, run `python check_u2os.py --csv /path/to/u2os_cdt1_gemenin.csv`. Source data are served by the original repository. The file metadata names Gavin D. Grant and Katarzyna M. Kedziora and identifies an ES-FUCCI acquisition on May 25, 2017. The Cell Cycle Browser article describes how its traces were extracted between two telophase events.

- Data and description: [Cell Cycle Browser download page](https://cellcycle.renci.org/download_all_data/)
- Collection and alignment: Borland et al., *Cell Systems* 7, 180–184.e4 (2018). [DOI](https://doi.org/10.1016/j.cels.2018.06.004)
- Reporter study linked by the CSV's citation metadata: Grant et al., *Cell Cycle* 17, 2496–2516 (2018). [DOI](https://doi.org/10.1080/15384101.2018.1547001)

## Coordinates and dense references

Use native fluorescence units, with Geminin(1/110)-Citrine on x and mCherry-Cdt1(30/120) on y. At each frame independently, center each channel over the cells in the given subset. For centered coordinates (x,y), the orientation of the major covariance axis is one half the argument of the mean of (x+iy)². Unwrap the doubled angle through consecutive frames, then halve it. Fit an unweighted least-squares line to the resulting 37 angles at 10-minute intervals. The relative eigengap equals the difference between the two covariance eigenvalues divided by their sum. The PCNA S-phase classification is a separate reporter readout excluded from rate fitting; slopes are defined in these native fluorescence coordinates.

Choose the first six hours after telophase, and also the six-hour window starting 30 minutes later, matching the two RPE1 window origins. All 25 tracks are complete over both windows. Split the tracks into subsets A (12 traces) and B (13 traces) by the SHA-256 hash of a fixed prefix plus cell identifier. The same split applies to both origins.

| Start after telophase | Dense slope, all 25 (°/h) | A / B slopes (°/h) | Leave-one-track-out range, all (°/h) | Largest absolute deviation from line (°) |
| --- | ---: | ---: | ---: | ---: |
| 0 min | −8.41 | −8.74 / −8.06 | −9.76 to −7.13 | 11.23 |
| 30 min | −9.96 | −10.54 / −9.17 | −11.10 to −8.70 | 11.18 |

At the first frame all tracks have PCNA phase code 1. At six hours 17 of 25 have code 2 (S phase), quantifying shifts in cell-cycle phase proportions across the window.

## Contribution of PCNA-defined phase composition

At each frame pool all 25 cells. The empirical total covariance equals the within-phase covariance (center both coordinates separately within each PCNA phase label, then pool the residuals) plus the between-phase covariance (covariance of the phase-specific mean vectors, weighted by cell counts). Use denominator 25 throughout. Repeating the dense analysis on the within-phase covariance changes the first-window slope from −8.41 to −6.91°/h. The between-phase term accounts for 11.4% of the total covariance trace at six hours and at most 30.4% in the window. The largest axial difference between the total and within-phase covariance is 14.12°. Centering by phase removes separation of phase-specific means while retaining the observed proportions and phase-specific covariances. The corresponding time series and the second window are in `results/phase-decomposition.csv`.

## Output tables

`results/dense.csv` contains the dense angles, fits, relative eigengaps and PCNA counts. `results/summary.csv` records the dense and deletion diagnostics. `results/phase-decomposition.csv` gives the total and within-phase axes, the between-phase share of the covariance trace and both fitted rates. `results/split.csv` identifies the two subsets.

Run `python plot_u2os.py` with Matplotlib to recreate Supplementary Fig. 1 (written locally as `u2os-check.pdf`). Panel a shows the two first-window subsets with their least-squares fits (dashed). Panel b shows the axis of the total covariance of all 25 cells and of its within-phase part, with their fits (dashed).
