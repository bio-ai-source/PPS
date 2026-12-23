# Figure sources for the manuscript

From the repository root, after installing the analysis dependencies, run

```sh
python tools/reproduce.py figures --out reproduced/figures --svg
python tools/reproduce.py verify
```

The figures command creates eleven main and three supplementary vector PDFs. The optional flag also writes editable SVGs with live text. Each script reads the archived input files. Use Liberation Sans for the closest match to the distributed PDFs. The layout uses a 180-mm design canvas and scales uniformly to the manuscript text width. The verification command checks the indexed workbook and the original statistical analyses, plus the additional comparisons in `check_views.py`.

For a single panel group, use a figure script such as `python reproduction/publication/fig08.py reproduced --svg`. For Figure 11, `python reproduction/publication/period/plot_figure.py --svg` writes to its own results folder. The same self-contained module appears in Additional file 2. All commands work offline after software installation.

## Inputs for the figures

Paths in the table are relative to `reproduction/`. The 147-sheet workbook keeps its original indexing. The files in `publication/data/` hold the additional data views and are checked on rendering. Treat acquisition and track identifiers as strings to retain leading and trailing zeros.

| Figure | Archived inputs and transformations |
| --- | --- |
| 1 | FUCCI label archive for 0303, `seq-circadian/results/collections.csv`, `concept-figure/concept-source-data.csv`, `design-survey/results/arms.csv`, and the pilot profile in `../examples/`. Each GEO series spans its own earliest and latest harvest. The matched Gaussian ellipses are an analytic illustration. |
| 2 | `rpe1-biology/results/` and the untreated and drug-treated label archives. The hourly snapshots use a common fluorescence scale. Use the complete-cycle denominator for the time-to-division curves. |
| 3 | `achievability/results/`. The relative starting phase minimizes the three-visit KL divergence. Displayed acute axis angles are computed separately for each visit. |
| 4 | `design-benchmark/results/` and `data/Figure-04c-trials.csv.gz`. Dots encode actual four-visit allocations. The paired comparisons evaluate joint PPS-risk with allocation on large errors across all nine budget-by-relaxation regimes. |
| 5 | `rpe1-destructive/results/` and the 0303 FUCCI labels. `data/Figure-05a-FUCCI.csv` provides the first shifted replay (150 distinct identifiers and three sample moments) and `data/Figure-05a-alternatives.csv` holds the middle-visit cells at the two alternative harvests. |
| 6 | `pilot-light/results/`, `seq-circadian/results/` and `seq-circadian/derived/scn-plane-neuron.csv.gz`. `data/Figure-06c-SCN.csv` records the twelve pilot centroids relative to their equal-visit centre. |
| 7 | `drug-robustness/results/`, `rpe1-biology/results/` and the treated FUCCI labels. Ellipses summarize the 73 tracks at the indicated postmitotic ages. |
| 8 | `seq-circadian/` and `seq-rpe1/`. `data/Figure-08a-expression.csv` contains standardized held-out means using a pilot-only depth regression. `data/Figure-08h-timing.csv` contains timings at 50 cells per visit alongside model-based budgets reoptimized across the tested range. |
| 9 | `extended-analyses/scn/` and `extended-analyses/liver/`. Unconditional acceptance at a 15-h period uses all 1,000 replays. Animal split curves use paired results within each of 36 overlapping training sets. |
| 10 | `extended-analyses/cross-study/`. `data/Figure-10ab-expression.csv` records 216 transformed expression means, gene-wise display scores, loadings and cell counts. Scores are used for display alone. Frozen coordinates are checked against all twelve original centroids. |
| 11 | `publication/period/` contains the full inputs, predictions and analysis. `results/liver_matched.csv` aligns the six ZT positions by ordinal index and reports both comparisons separately for each study. Each ratio in Figure 11 uses the best competing MSE as numerator. Figure 10 reports the daily model relative to each fixed rival separately. |
| S1–S3 | `external-check/results/`, `extended-analyses/fixed-budget/` and `schedule-audit/scn-all-triples.csv`. The scripts retain the colours specified by the supplementary captions. |

The plotting programs in the individual analysis directories support the original analysis workflow and workbook. For the article artwork, use the driver above or the scripts in this directory.
