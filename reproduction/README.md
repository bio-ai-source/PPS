# Reproduction materials

Analysis scripts, [bundled data](../docs/data.md), figure generators and the `Source-Data.xlsx` builder for *Phase-profiled separation resolves temporal aliasing and optimizes sampling design for cyclic single-cell time courses*.

Install the root `ppsdesign` package and analysis dependencies from the repository root:

```sh
python -m pip install -r reproduction/requirements.txt
python -m pip install -e ".[test]"
```

## Check archived results and regenerate figures

From the [repository root](../README.md#reproducing-the-manuscript):

```sh
python -m pytest -q
python tools/reproduce.py verify
python tools/reproduce.py figures --out reproduced/figures --svg
python tools/reproduce.py workbook --out reproduced
```

The driver works in a temporary copy. It verifies the bundled workbook against the source tables, checks the FUCCI files and GEO survey, then runs analytical checks, selected reruns and archived-result comparisons. Figure and workbook outputs go to the chosen output directory. To rerun a complete analysis, use the module guides below in a separate working copy because some scripts write to their own `results/` directories.

For individual checks from this `reproduction/` directory, use

```sh
python extended-analyses/reproduce.py check
python -c "import source_data; source_data.check()"
python verify_band_designs.py  # Continuous-band certificates in Supplementary Notes 3, 5 and 10
python allocation-certificates/verify_allocation.py Source-Data.xlsx
python allocation-certificates/verify_rival_band.py Source-Data.xlsx
```

The driver uses single-threaded BLAS. For individual reruns in a POSIX shell, set

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

## Figures and scripts

Run `python figures-main/build_main_figures.py manuscript-figures` from `reproduction/` to redraw Figs. 1–11 and all three supplementary figures. The standalone Figure 11 inputs and scripts are also distributed in Additional file 2. Append `--svg` to request editable versions. See [publication/README.md](publication/README.md) for additional source tables and display conventions.

| Figure | Script | Source data |
| --- | --- | --- |
| Fig. 1 Concept and GEO survey | `publication/fig01.py` | `concept-figure/`, `design-survey/results/`, `rpe1-reproduction/labels/`, `seq-circadian/results/` |
| Fig. 2 Covariance-axis biology in RPE1 | `publication/fig02.py` | `rpe1-biology/results/`, FUCCI label archives |
| Fig. 3 Achievability and calibrated sets | `publication/fig03.py` | `achievability/results/` |
| Fig. 4 Schedule and allocation benchmark | `publication/fig04.py` | `design-benchmark/results/` |
| Fig. 5 Destructive live-cell RPE1 replays | `publication/fig05.py` | `rpe1-destructive/results/`, `publication/data/Figure-05a-FUCCI.csv` |
| Fig. 6 Sparse-pilot planning and weighting | `publication/fig06.py` | `pilot-light/results/`, `seq-circadian/results/`, `publication/data/Figure-06c-SCN.csv` |
| Fig. 7 Palbociclib-treated cells | `publication/fig07.py` | `drug-robustness/results/`, `rpe1-biology/results/`, treated FUCCI label archive |
| Fig. 8 Destructive single-cell sequencing | `publication/fig08.py` | `seq-circadian/results/`, `seq-rpe1/results/`, `seq-rpe1/derived/`, `seq-circadian/derived/`, `publication/data/Figure-08*.csv` |
| Fig. 9 Whole-domain localization and liver holdouts | `publication/fig09.py` | `extended-analyses/scn/`, `extended-analyses/liver/` |
| Fig. 10 Cross-study external validation | `publication/fig10.py` | `extended-analyses/cross-study/`, `publication/data/Figure-10ab-expression.csv` |
| Fig. 11 SCN and liver periods | `publication/period/plot_figure.py` | `publication/period/input/`, `publication/period/results/` |
| Supplementary Fig. 1 U2OS phase composition | `publication/supp01.py` | `external-check/results/` (plot), `source-data/analysis-blocks/` (workbook) |
| Supplementary Fig. 2 Fixed-budget design | `publication/supp02.py` | `extended-analyses/fixed-budget/` |
| Supplementary Fig. 3 All 220 SCN schedules | `publication/supp03.py` | `schedule-audit/scn-all-triples.csv` |

## Complete SCN schedule comparison and analytical checks

The [schedule-audit directory](schedule-audit/) implements the complete 220-triple SCN evaluation (Table 1, Supplementary Fig. 3 and Supplementary Note 11). From `reproduction/`, run `python schedule-audit/scn_all.py` to regenerate `schedule-audit/scn-all-triples.csv` and `schedule-audit/scn-ranks.csv`, then `python schedule-audit/scn_repeat.py` for the 10,000-draw paired Monte Carlo precision check. All summary tables are indexed inside `Source-Data.xlsx`.

Individual summary and analytical verification checks can also be invoked directly from `reproduction/`:

```sh
python verify_empirical.py
python verify_reflection_bound.py
python extended-analyses/cross-study/check_prediction_exact.py
python schedule-audit/check_audit.py
```

## Analyses by Supplementary Note

* **Supplementary Note 1 (GEO collection schedule survey)**: `design-survey/assay_arms.py` (reruns offline from the cached series and sample records). Figure 1d and Note 1 use the assay-specific `arm*.csv` tables (`arm-screen.csv` accounts for all 311 series, `arms.csv` lists the 35 qualifying arms, `arm-samples.csv` records the GSM evidence for each included time, and `arm-summary.csv` tabulates timing classes). Shared timestamp parsing and schedule classification utilities live in `design-survey/survey.py`.
* **Supplementary Note 2 (RPE1 reporter geometry and U2OS phase composition)**: `rpe1-biology/` (`biology.py`, `drug.py`, `check_biology.py`) and `external-check/` (`check_u2os.py`, `plot_u2os.py`).
* **Supplementary Note 3 (PPS theory, error bounds, curvature limits and minimax allocation)**: `verify_pps.py`, `verify_band_designs.py`, `simulate_separation.py`, `validate_pps.py`, `profile_eigenvalues.py`, `resolution-theory/`, `rival-power/`, `angular-directions/`, `model-tolerance/` and [allocation.py](../src/ppsdesign/allocation.py).
* **Supplementary Note 4 (Calibrated tests and confidence sets)**: `achievability/` (`plr.py`, `maximin.py`, `gap_decomposition.py`, `cell_counts.py`, `benchmark_sets.py`, `check_achievability.py`).
* **Supplementary Note 5 (Schedule design criteria and Gaussian benchmarks)**: `design-benchmark/` (`design_grid.py`, `rpe1_calibrated.py`, `confirm_zz_mse.py`, `check_design.py`), `design-sensitivity/` and `estimator-benchmark/`.
* **Supplementary Note 6 (Destructive live-cell RPE1 replays and finite-sample resolution)**: `rpe1-destructive/` (`destructive_replay.py`, `prospective_prediction.py`, `sync_error.py`, `calibrated_sets.py`, `check_destructive.py`), `rpe1-reproduction/`, `rpe1-windows/`, `rpe1-transfer/`, and `pilot-light/tolerance_theory.py resolution`.
* **Supplementary Note 7 (Sparse-pilot planning and heterogeneous information)**: `pilot-light/` (`ladder.py`, `ladder_tolerance_aware.py`, `rule_comparison.py`, `check_pilot_light.py`), `seq-circadian/compare_weighted_designs.py`, and `seq-circadian/scn_budget_tolerance.py`.
* **Supplementary Note 8 (Palbociclib calibration and certified allocations)**: `drug-robustness/` (`drug_robustness.py`, `twins.py`, `plr_bootstrap.py`, `cohort_bootstrap_plr.py`, `replay_allocations.py`, `allocation_track_sensitivity.py`, `prefix_allocation.py`, `robust_prefix_allocation.py`), `allocation-certificates/` (`verify_allocation.py`, `verify_rival_band.py`) and `extended-analyses/drug/`.
* **Supplementary Note 9 (Rotating means, batch invariance and transcriptomic readouts)**: `model-extensions/` (`mean_theory.py`, `mean_simulation.py`, `rpe1_mean_batch.py`, `check_extensions.py`), `seq-circadian/`, `seq-rpe1/` and `extended-analyses/readout/`.
* **Supplementary Note 10 (Whole-domain localization and held-out animal validation)**: `extended-analyses/scn/` and `extended-analyses/liver/`.
* **Supplementary Note 11 (Finite-budget cell allocation and curvature transfer)**: `extended-analyses/fixed-budget/` (`python extended-analyses/reproduce.py fixed-budget`).
* **Supplementary Note 12 (Cross-study validation across independent liver cohorts)**: `extended-analyses/cross-study/` (`python extended-analyses/reproduce.py cross-study`).
* **Supplementary Note 13 (Software package)**: [package source](../src/ppsdesign/) and [planning guide](../docs/planning.md).
