# Period discrimination and prediction at complementary harvests

Additional file 2 for *Phase-profiled separation resolves temporal aliasing and optimizes sampling design for cyclic single-cell time courses*

## Reproduce Figure 11

Use Python with NumPy, SciPy and Matplotlib. The analysis was checked with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8. From the extracted directory, run

```sh
python analysis.py
python plot_figure.py
```

The first command regenerates all six CSV tables in `results/`. The second recomputes the tables and writes the vector figure to `results/Figure-11.pdf`. No network connection or cell-level data are needed. The bundled tables are the reference outputs. The plotting routine uses Liberation Sans, Arial or DejaVu Sans, in that order. Use `python plot_figure.py --svg` to export an editable vector copy as well.

## Inputs and provenance

The input CSVs are aggregate data. The source release is [ppsdesign 1.0.0](https://github.com/bio-ai-source/PPS).

- `input/scn_counts.csv` contains the two PPS rows from main Table 1 and the strongest equally spaced schedule from `reproduction/schedule-audit/scn-all-triples.csv` at the shared allowance. Each row uses 600 neurons, three visits, the common 3.68-degree allowance and 1,000 paired replays. Localized and joint counts for the PPS designs equal the percentages in Table 1 multiplied by ten.
- `input/scn_ranks.csv` contains the combined endpoint rows from [scn-ranks.csv](https://github.com/bio-ai-source/PPS/blob/main/reproduction/schedule-audit/scn-ranks.csv) for CT18, 42 and 54. The columns for the forecast and the best regular design are success counts. Schedule-specific corresponds to “own” in the source.
- `input/liver_centroids.csv` reproduces the study, collection time, eligible count and two frozen-plane coordinates from [fig10-clock-centroids.csv](https://github.com/bio-ai-source/PPS/blob/main/reproduction/extended-analyses/cross-study/fig10-clock-centroids.csv). The six centroids per study use all eligible nuclei or cells in Fig. 10a,b. Equal weights apply to harvests. Counts document the composition of each centroid. The projection was learned in GSE145197 and held fixed.

## SCN endpoints

The only named rival inside [11.1, 19.1] degrees per hour is 12 degrees per hour, corresponding to a 30-h period. Each localized replay retains the reference. Subtracting joint success from localization therefore counts localized replays compatible with 30 h. Figure 11a expresses all three fractions relative to the 1,000 replays for each schedule. The decomposition file also supplies counts for all three disjoint outcomes. The conditional percentage uses the localized total as denominator.

For each design, budget and allowance, consider the success probability conditional on the archived cell pools and pilot. Two-sided Clopper–Pearson intervals use a tail probability of 0.05/(2 × 880) over 220 schedules, two budgets and two allowances. The union bound permits dependence between designs. Because the upper confidence limit increases with the success count, the largest regular count gives the upper limit for all 30 regular designs in the same stratum. Subtracting it from the forecast lower limit gives the simultaneous lower bound for the gain. These limits quantify Monte Carlo precision.

## Liver clock prediction

The unit of comparison is a three-harvest design. The 20 overlapping designs in a cohort reuse the same six harvests. Each design withholds the complementary three time points from the fit. Times are measured in hours after lights on. The last-to-first gap closes a 24-h cycle. The sorted gaps define three classes.

With unit directional weights, the PPS score is the minimum of (3 − |Σ exp(2πidt/24)|)/2 over d = 1, 2, 3 cycles per day, the distinct absolute differences between the daily wave and its competitors. The three scores are (3 − √3)/2 for gaps 4, 8 and 12 h, 1/2 for gaps 4, 4 and 16 h, and 0 for regular 8-h sampling. Time stamps alone determine the ranking.

Write z = PC1 + i PC2. Fit a constant and, separately, each of the waves a + b exp(2πikt/24) for k = 1 to 4 using complex least squares. The intercept a and complex amplitude b are fitted using only the three training times. If the wave is constant there, set b to zero and fit the mean. On the regular grids the 24-h and 6-h waves span the same training space, so a unique choice between them is impossible from training loss alone.

We count a unique training win if the 24-h mean squared error is lower than every competing training error by more than 10⁻¹⁰. The prediction criterion compares the errors of the same five fits on the other three centroids with the same tolerance. The joint endpoint requires both. Prediction errors are averages of squared Euclidean distances in the frozen plane. A triple contributes once to its own class. Figure 10e,f separately evaluates the prediction task using sampled cells at fixed frequencies.

## Matching the two calendars

Panels b and c plot the 20 triples of each study, and gold rings mark the triples that succeed in both. Matching aligns the same three indices on the six-harvest calendars, ordered from ZT2 in GSE288579 and ZT3 in GSE292219. Within each calendar and each training or withheld set, the plotted comparison is log2(best competing MSE divided by daily MSE), with ties set to zero. The best competing model is chosen separately for each comparison. The joint indicator is the product of the two win indicators. The cross-cohort count is the sum of the products of the two cohort-specific joint indicators for matched triples. The ordering and matching use the calendar alone. The comparison is descriptive across overlapping subsets.

Panel d shows the real components of unit complex waves with a common phase at the first harvest. Their relative phase accumulates at 45 degrees per hour. The 8-h grid samples equal phases, while 12 h gives opposite phases. The predictions in panels b and c use the fitted complex models described above.

## Output files

| File | Contents |
|---|---|
| scn_decomposition.csv | Counts and conditional compatibility with 30 h |
| scn_simultaneous_limits.csv | Family size, limits and lower gain in percentage points |
| liver_summary.csv | Six cohort-by-gap groups with PPS scores, denominators and outcome counts |
| liver_triples.csv | All 40 study–schedule combinations, indicators and training and prediction errors for each fit |
| liver_predictions.csv | All 600 predictions, observed and predicted coordinates, and squared errors |
| liver_matched.csv | Matching indices and ZTs, both log ratios in each cohort, per-cohort and cross-cohort joint indicators |
| Figure-11.pdf | Figure 11, panels a–d |
