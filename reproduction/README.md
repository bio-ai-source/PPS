# Reproduce the submitted results

This directory corresponds to the Polished v2 submission of *Collection timing for resolving rotation rates from destructive single-cell snapshots*. It contains the underlying analysis scripts, trial tables, per-cell summaries, label subsets, reference figure PDFs and original Source Data workbook. Paths printed by the workbook's Index are relative to this directory. The standalone planning library and examples are one directory above it.

## Reviewer run

Start in the **repository root**, with Python 3.13.2 and the dependencies below. The basic planning package needs only NumPy and SciPy. The reference run used 64-bit Windows 11 on an Intel Core i9-13900H CPU. For the supplementary mathematical plots (S1–S3), install XeLaTeX with `fontspec`, `lmodern`, `amsmath` and `pgf`. The main figures, workbook and numerical checks run with Python alone.

```sh
python -m pip install -r reproduction/requirements.txt
python -m pip install .
python examples/quickstart.py
python -m pytest -q
python tools/reproduce.py verify
python tools/reproduce.py figures --out reproduced
python tools/reproduce.py figures --supplement --out reproduced
python tools/reproduce.py workbook --out reproduced
```

The runner uses a temporary working copy and single-threaded BLAS. Use `--out` to choose where results are written. The reference machine took about 1 second for the planning demo, 2 minutes for the evidence checks, 47 seconds for all 34 figures, and 27 seconds for the workbook. Allow a few minutes for a fresh analysis environment, depending on download speed. Installing the toolkit with NumPy and SciPy already present took about 5 seconds. The planning toolkit was tested on Python 3.10.19, 3.11.14 and 3.13.2. All reference runs used a CPU.

| Check | Expected result |
| --- | --- |
| Workbook | 145 worksheets including Index. The checker reconciles 110 CSV-backed sheets, the foundational tables, the allocation table and 5,619 unique track labels. |
| RPE1 headline | At 50 cells per visit, the median across nine acquisitions for retaining the reference and excluding both ±60°/h rivals is 81.3% for planned visits and 0.0% for equal spacing. |
| Circadian headline | At 200 neurons per visit, common zero tolerance gives 93.9% versus 83.0% joint success. Using the common PPS-pilot tolerance gives 88.8% versus 75.4%, PPS versus normalized window. Each comparison uses 1,000 matched replays. |
| Allocation certificate | At a 60°/h rival, the optimum integer pair has 34 and 38 cells under the fitted weights. For the continuous rival-band objective under the manuscript's floor, (30, 25, 17) attains a worst score in (1.59488424, 1.59488425). |

The headline checker recomputes the reported proportions from counts. The other checks recalculate analytical identities, benchmark performance from stored trial streams, held-out cell splits, selected empirical replay outcomes, and interval certificates. To repeat all Monte Carlo draws, use the analysis entry points below. [Headline calculations](verify_headlines.py) · [Source Data](Source-Data.xlsx)

Release validation also rebuilt the three GEO datasets from verified raw files. The SCN and fly cell tables and the RPE1 cell, count and QC tables matched the submission row for row. The Zenodo range extractor produced the same treated-label ZIP by SHA-256. The four U2OS tables reproduced from the original download agreed to an absolute tolerance of 1.2 × 10⁻¹³. The multi-hour Monte Carlo stages are distributed with their original trial streams and rerun commands.

## Main figure map

| Figure | Plotting entry point | Input records or analysis | Workbook lookup |
| --- | --- | --- | --- |
| 1. Aliasing and timing | [plot_concept.py](concept-figure/plot_concept.py) | RPE1 pilot profile (panels a,b are schematic) | `Fig1 cd` |
| 2. Biological meaning of the axis | [plot_fig2.py](figures-main/plot_fig2.py) | [RPE1 biology](rpe1-biology/README.md) and FUCCI labels | `Fig2ab summary` through `Fig2f information` |
| 3. Bounds and calibrated sets | [plot_achievability.py](achievability/plot_achievability.py) | Gaussian trials, power and cells-to-exclusion | `Fig3a gap`, `Fig3b curves`, `Fig3c counts`, `Fig3 KL80` |
| 4. Schedules and cell allocations | [plot_fig4_design.py](figures-main/plot_fig4_design.py) | Confirmatory results in `design-benchmark-v2/results/` | `Fig4 plotted` and supporting Fig4 sheets |
| 5. Held-out destructive replays | [make_figures.py](rpe1-destructive/make_figures.py) | `rpe1-destructive/results/` | `Fig5ab destructive` through `Fig5e calibrated sets` |
| 6. Pilot inputs | [plot_fig_pilot_light.py](figures-main/plot_fig_pilot_light.py) | Planning ladder, held-out calibration and SCN comparisons | `Fig6 plotted` and supporting Fig6 sheets |
| 7. Drug-treated cells | [plot_fig_drug.py](figures-main/plot_fig_drug.py) | Treated-cohort power and calibrated sets | `Fig7 plotted` and supporting Fig7 sheets |
| 8. Single-cell sequencing | [plot_fig8_sequencing.py](figures-main/plot_fig8_sequencing.py) | Mouse/fly clock data and RPE1 sequencing planes | Sheets starting with `Fig8` |
| 9. Planning and sample size | [plot_fig9_guide.py](figures-main/plot_fig9_guide.py) | RPE1 pilot and `achievability/results/` | Sheets starting with `Fig9` |

The runner writes PDFs named by **published figure number**. A few historical scripts use filenames such as `main-02-separation.pdf` internally for Supplementary Fig. 1 in Polished v2. The explicit map for every supplementary panel group is in the runner. Eight archived PDFs were originally generated with Liberation Sans and other Matplotlib versions. On the reference Windows system 26 of 34 regenerated figures were pixel-identical at 120 dpi. The other eight had the same page dimensions and vector drawing counts, with font/rendering differences. The supplied figure PDFs preserve the submission rendering. [Figure-to-asset map](../tools/reproduce.py)

## Replay individual analyses

For the scripts in this table, open a terminal in **`reproduction/`**. Run scripts with `python path/to/script.py`. Where a cell lists several filenames, run them separately in the given order. The original generators write results into their analysis folders. Use a separate checkout when regenerating stored trials. For consistent numerical execution set `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `OMP_NUM_THREADS` to `1` before starting Python. On PowerShell use `$env:OPENBLAS_NUM_THREADS="1"` and analogously for the other two variables. On POSIX shells use `export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1`.

| Supplementary note | Start / restart points | Checks and outputs |
| --- | --- | --- |
| 1. Foundations | `verify_pps.py`, `profile_eigenvalues.py`, `reproduce_figure2.py`. Additional checks use `resolution-theory/`, `angular-directions/` and `rival-power/` | Independent Gaussian KL, projected sets and alias-displacement tests (Fig. S1) |
| 2. Calibrated sets | Follow the exact sequence in the [achievability README](achievability/README.md), including `plr.py --plugin` and `cell_counts.py --refine-maximin`. `validate_pps.py` reruns the foundational validation | `achievability/check_achievability.py` (Fig. 3 and S2) |
| 3. Design benchmarks | `schedule-benchmark/benchmark.py`, then in `design-benchmark-v2/` run `benchmark_v2.py`, `rpe1_calibrated.py`, `confirm_zz_mse.py`, `make_tables.py`, `plot_figures.py`. Sensitivity and estimator pipelines have separate [design](design-sensitivity/README.md) and [estimator](estimator-benchmark/README.md) instructions | `design-benchmark-v2/check_v2.py` recomputes performance from the archived trials (Fig. 4 and S3–S7) |
| 4. Rotating means and learned planes | In `model-extensions/` run `mean_theory.py`, `mean_simulation.py`, `rpe1_mean_batch.py`, `highdim_simulation.py`, `plot_extensions.py` | `check_extensions.py` (Fig. S8–S9) |
| 5. Untreated RPE1 | In `rpe1-destructive/` run `destructive_replay.py`, `prospective_prediction.py`, `sync_error.py`, `calibrated_sets.py`, `summarize.py`, `make_tables.py`, `make_figures.py`. The [label-based replay guide](rpe1-reproduction/README.md) covers split halves, transfer and model tolerance | `rpe1-destructive/check_rpe1_v2.py` verifies disjoint splits and non-reuse (Fig. 5 and S10–S16). Fig. S13 uses the Note 11 resolution script |
| 6. Meaning of axis rotation | `rpe1-biology/biology.py`, `rpe1-biology/drug.py`, `rpe1-biology/figures.py` | `rpe1-biology/check_biology.py` (Fig. 2 and S17–S20) |
| 7. U2OS | `external-check/check_u2os.py` downloads the original data or reads a local CSV, then `external-check/plot_u2os.py` | SHA-256 of the input and four derived tables (Fig. S21) |
| 8. Sequencing | Follow the [clock sequencing](seq-circadian/README.md) and [RPE1 sequencing](seq-rpe1/README.md) pipelines. Restart offline at the plane/coordinate steps using the bundled `derived/` tables. Add `seq-circadian/compare_weighted_designs.py` for the weighted-window comparison | `seq-circadian/check_circadian.py` and `seq-rpe1/check_seq_rpe1.py` (Fig. 8 and S22–S23) |
| 9. GEO metadata | `design-survey/survey.py parse`, `design-survey/survey.py summarize`, `design-survey/plot_survey.py` | Frozen GEO responses, inclusion rules and adjudications (Fig. S24) |
| 10. Planning tool | Install the repository root and run the [demo](../examples/quickstart.py) and unit tests | Figures 1 and 9 with tested alias, KL, cell-budget and allocation benchmarks |
| 11. Pilot, tolerance and drug robustness | In `pilot-light/` run `ladder.py`, `ladder_tolerance_aware.py`, `calibration.py`, `scn_pilot.py`, `scn_tolerance.py`, `ladder_robust.py`, `plr_tolerance.py`, `rule_comparison.py`, `make_tables.py`. For the treated cohort use `drug-robustness/drug_robustness.py`, `twins.py`, `cohort_bootstrap_valid.py`, `plr_bootstrap.py` and `cohort_bootstrap_plr.py` in that folder. Additional runs are `design-benchmark-v2/robust_allocation.py`, `seq-rpe1/time_rescaling.py` and `seq-rpe1/slowing_factor.py` | `pilot-light/check_pilot_light.py` (Fig. 6–7). Run `pilot-light/tolerance_theory.py resolution`, then `pivot`, `tolerance_theory_summary.py` and `plot_tolerance_theory.py` in that folder for Fig. S13/S25. `scn_noise_aware_named.py` checks matched SCN schedules |
| 12. Allocation and curved trajectories | `drug-robustness/replay_allocations.py`, `allocation_track_sensitivity.py`, `prefix_allocation.py`, `robust_prefix_allocation.py` in that folder. The matched budget study is `seq-circadian/scn_budget_tolerance.py` | `drug-robustness/check_allocation_replays.py`. Run each verifier in `allocation-certificates/` with `Source-Data.xlsx` as its argument |

The release preserves seeds and split definitions in their original scripts. The untreated destructive study uses seed 2026112904, and the two sequencing studies use 2026113001 with named substreams. The confirmatory design stream records `[706139, 3]` and the RPE1-calibrated seed 20261130. For example, the achievability calibration uses 200,000 null draws and 4,000 experiments per schedule and takes tens of minutes for a single stage. [Destructive split and RNG](rpe1-destructive/common.py) · [Sequencing seed and splits](seq-circadian/common.py) · [Confirmatory metadata](design-benchmark-v2/results/confirm-meta.json)

For upstream checksums, preprocessing and accession numbers see the [data guide](../docs/data.md). The submission fingerprints and availability text are in the [release record](../docs/availability.md).
