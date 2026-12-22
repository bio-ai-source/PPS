"""Build Source-Data.xlsx: worksheets ordered strictly sequentially by
Main Figs. 1-10, Table 1, Supplementary Figs. 1-3, and Supplementary Notes 1-12,
each verified cell-by-cell against its source table.

    python source_data.py
"""
import csv
import gzip
import json
import sys
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.hyperlink import Hyperlink

csv.field_size_limit(sys.maxsize if sys.maxsize < 2**31 else 2**31 - 1)
PAPER = Path(__file__).resolve().parent
TARGET = PAPER / "Source-Data.xlsx"

# 1. Main Figures 1-10 in strict figure and panel order
MAIN = [
    ("Fig1 cd", "Fig. 1c,d: separation curves and cell budgets at the hardest rival (RPE1 pilot elongation); GEO schedule classes", "concept-figure/concept-source-data.csv"),
    ("Fig2a trajectory", "Fig. 2a: untreated acquisition 0303 mean reporter coordinates, one-standard-deviation ellipses and progression arrows", "rpe1-biology/results/fig2a-progression-path.csv"),
    ("Fig2ab summary", "Fig. 2a,b: covariance axis against direction of mean progression, by acquisition", "rpe1-biology/results/axis-tangent-summary.csv"),
    ("Fig2ab curves", "Fig. 2a,b: axis and progression direction by age", "rpe1-biology/results/axis-tangent-curves.csv"),
    ("Fig2c strata", "Fig. 2c: G1 tertiles within acquisitions", "rpe1-biology/results/within-acquisition-strata.csv"),
    ("Fig2c acquisitions", "Fig. 2c: rates, G1 and cycle durations by acquisition", "rpe1-biology/results/acquisition-summary.csv"),
    ("Fig2c rescaling", "Fig. 2c: exact effect of uniform slowing", "rpe1-biology/results/time-rescaling-calibration.csv"),
    ("Fig2d drug axis", "Fig. 2d: axis and anisotropy of untreated and drug-treated cells", "rpe1-biology/results/drug-dense-curves.csv"),
    ("Fig2e cycles", "Fig. 2e: per-track cycle and G1 markers", "rpe1-biology/results/track-markers.csv"),
    ("Fig2f information", "Fig. 2f and Supplementary Note 8: angular information per cell by age", "rpe1-biology/results/information-profiles.csv"),
    ("Fig3a gap", "Fig. 3a: exclusion against closest-law divergence, 88 schedules", "achievability/results/gap-decomposition.csv"),
    ("Fig3b curves", "Fig. 3b: exclusion against cells per visit", "achievability/results/cell-count-curves.csv"),
    ("Fig3c counts", "Fig. 3c and Supplementary Table 1: cells per visit for 80% and 90% exclusion", "achievability/results/cell-counts.csv"),
    ("Fig3 KL80", "Fig. 3: divergence needed for 80% exclusion by procedure", "achievability/results/kl-for-80.csv"),
    ("Fig4 plotted", "Fig. 4: values plotted in panels a-e", "figures-main/fig4-source-data.csv"),
    ("Fig4a performance", "Fig. 4a: confirmatory four-visit benchmark, all rules and budgets", "design-benchmark/results/confirm-performance.csv"),
    ("Fig4b contrasts", "Fig. 4b: paired contrasts of PPS rules against alternatives", "design-benchmark/results/confirm-paired-contrasts.csv"),
    ("Fig4de RPE1-calibrated", "Fig. 4d,e: RPE1-calibrated three-visit design (confirmatory)", "design-benchmark/results/confirm-config-b-performance.csv"),
    ("Fig4e floor", "Fig. 4e: every-estimator Bayes bound of the best schedule", "design-benchmark/results/config-b-lower-bound-floor.csv"),
    ("Fig5a destructive", "Fig. 5a: destructive and with-replacement replays", "rpe1-destructive/results/destructive-summary.csv"),
    ("Fig5a dense reference", "Fig. 5a: dense-reference slopes and curvature (50/50 split)", "rpe1-destructive/results/destructive-gold.csv"),
    ("Fig5b predictions", "Fig. 5b: pilot predictions and observed outcomes (20/30/50 split)", "rpe1-destructive/results/prospective-predictions.csv"),
    ("Fig5c sync", "Fig. 5c: synchronization error", "rpe1-destructive/results/sync-error-summary.csv"),
    ("Fig5d calibrated sets", "Fig. 5d and Supplementary Table 2: Wald, bootstrap and tolerance-widened sets", "rpe1-destructive/results/calibrated-summary.csv"),
    ("Fig5e curvature", "Fig. 5e: centred held-out axis residuals from the dense reference by acquisition and time", "rpe1-destructive/results/fig5f-curvature.csv"),
    ("Fig6 plotted", "Fig. 6: values plotted in panels a-e", "figures-main/fig6-source-data.csv"),
    ("Fig6ab planning sources", "Fig. 6a,b: planning sources by acquisition, origin, budget and tolerance", "pilot-light/results/ladder-rules.csv"),
    ("Fig6a tolerance-aware", "Fig. 6a: plans including the declared tolerance", "pilot-light/results/ladder-tolerance-aware.csv"),
    ("Fig6c SCN pilot info", "Fig. 6c: per-neuron planning weights in the 20% SCN pilot", "seq-circadian/results/planning-mean-information.csv"),
    ("Fig6e six settings", "Fig. 6e: individual PPS and forecast rules, equal spacing and ties grouped by design criterion", "pilot-light/results/rule-comparison.csv"),
    ("Fig7 plotted", "Fig. 7: values plotted in panels a-e", "figures-main/fig7-source-data.csv"),
    ("Fig7abc window twins", "Fig. 7a-c: tied twins of the unweighted spectral window", "drug-robustness/results/window-twins.csv"),
    ("Fig7b arcs", "Fig. 7b: palbociclib designs by cells per visit and arc construction", "drug-robustness/results/power-curves.csv"),
    ("Fig7bc calibrated sets", "Fig. 7b,c and Supplementary Table 3: palbociclib designs, bootstrap-calibrated profile-likelihood sets", "drug-robustness/results/plr-bootstrap.csv"),
    ("Fig7d cohort bootstrap", "Fig. 7d: 200 resampled cohorts, profile-likelihood sets", "drug-robustness/results/cohort-bootstrap-plr.csv"),
    ("Fig7e arc validity", "Fig. 7e: retention and exclusion by arc construction", "drug-robustness/results/arc-validity.csv"),
    ("Fig8a SCN collections", "Fig. 8a: SCN collection means and covariance axes in the pilot clock plane", "seq-circadian/results/collections.csv"),
    ("Fig8a rates", "Fig. 8a: rates by dataset and plane. SCN reference rates are 15 degrees/h for means and 7.5 degrees/h for axes", "seq-circadian/results/rates.csv"),
    ("Fig8b destructive replays", "Fig. 8b and Supplementary Table 5: destructive replays of named schedules (SCN neurons)", "seq-circadian/results/design-named.csv"),
    ("Fig8c predictions", "Fig. 8c: pilot predictions and destructive replays, every schedule and budget", "seq-circadian/results/design-replays.csv.gz"),
    ("Fig8c calibration", "Fig. 8c: calibration of the pilot predictions", "seq-circadian/results/design-calibration.csv"),
    ("Fig8d fly plates", "Fig. 8d: dispersion between replicate fly plates", "seq-circadian/results/fly-plate-dispersion.csv"),
    ("Fig8e RPE1 plane", "Fig. 8e: transcriptome-only plane of 5,422 RPE1-FUCCI cells", "seq-rpe1/derived/plane-coordinates.csv.gz"),
    ("Fig8e gene loadings", "Fig. 8e: RNA-plane gene loadings underlying the S and G2/M arrows", "seq-rpe1/results/plane-loadings.csv"),
    ("Fig8f information", "Fig. 8f: angular information per cell by age and plane", "seq-rpe1/results/avatar-profiles.csv"),
    ("Fig8g predictions", "Fig. 8g: predicted success by readout, schedule and cell count", "seq-rpe1/results/predictions.csv"),
    ("Fig8g replays", "Fig. 8g and Supplementary Table 6: cycle-matched replays by readout and schedule", "seq-rpe1/results/replays.csv"),
    ("Fig9 plotted", "Fig. 9: values plotted in panels a-d, including theoretical overlap thresholds and empirical training tolerances (d)", "figures-main/fig9-source-data.csv"),
    ("Fig9a SCN acceptance", "Fig. 9a: fraction of held-out SCN replays accepting each rate, by schedule", "extended-analyses/scn/acceptance_curves.csv"),
    ("Fig9b SCN confidence sets", "Fig. 9b and Supplementary Table 8: whole-domain localization and named-rival exclusion in SCN replays", "extended-analyses/scn/whole_domain.csv"),
    ("Fig9c liver", "Fig. 9c: mean held-out mouse liver performance by schedule rule, budget and tolerance", "extended-analyses/liver/liver-summary.csv"),
    ("Fig10ab clock centroids", "Fig. 10a,b: frozen GSE145197 clock-plane projections of external liver harvest centroids and platform offsets", "extended-analyses/cross-study/fig10-clock-centroids.csv"),
    ("Fig10cd liver outcomes", "Fig. 10c,d and Supplementary Table 10: external liver studies across frozen-origin and offset-profiled Wald tests", "extended-analyses/cross-study/study-results.csv"),
    ("Fig10ef unseen harvests", "Fig. 10e,f: prediction error at each entirely withheld target liver harvest", "extended-analyses/cross-study/library-predictions.csv"),
]

# 2. Supplementary Figures 1-3 (and Table 1) in strict sequential order
SUPP_FIG1_BLOCKS = [
    ("SuppFig1 U2OS dense axes", "Supplementary Fig. 1 and Note 2: U2OS framewise covariance axes", "source-data/analysis-blocks/u2os-dense-axes.json.gz"),
    ("SuppFig1 U2OS phase", "Supplementary Fig. 1 and Note 2: within-phase and between-phase covariance in U2OS", "source-data/analysis-blocks/u2os-phase-composition.json.gz"),
    ("SuppFig1 U2OS reference", "Supplementary Fig. 1 and Note 2: U2OS slope, eigengap and leave-one-out checks", "source-data/analysis-blocks/u2os-reference.json.gz"),
    ("SuppFig1 U2OS split", "Supplementary Fig. 1 and Note 2: U2OS track assignments to disjoint subsets", "source-data/analysis-blocks/u2os-split.json.gz"),
]

SUPP_FIG2_CSVS = [
    ("SuppFig2ab RPE folds", "Supplementary Fig. 2a,b and Supplementary Table 9: fixed-budget RPE1 fold outcomes", "extended-analyses/fixed-budget/rpe-folds.csv"),
    ("SuppFig2c SCN designs", "Supplementary Fig. 2c: combined SCN named-rival and localization outcomes", "extended-analyses/fixed-budget/scn-designs.csv"),
    ("SuppFig2d liver designs", "Supplementary Fig. 2d: fixed-budget animal-held-out liver outcomes", "extended-analyses/fixed-budget/liver-summary.csv"),
]

SUPP_FIG3_CSVS = [
    ("Table1 SuppFig3 SCN triples", "Table 1, Supplementary Fig. 3 and Note 11: empirical outcomes for all 220 equal-count SCN triples", "schedule-audit/scn-all-triples.csv"),
    ("SuppFig3 SCN ranks", "Supplementary Fig. 3 and Note 11: endpoint rankings across all 220 SCN triples", "schedule-audit/scn-ranks.csv"),
    ("SuppFig3 SCN precision", "Supplementary Note 11: 10,000-draw paired Monte Carlo precision summary for three SCN schedules", "schedule-audit/scn-repeat.csv"),
]

# 3. Supplementary Notes 1-12 strictly ordered (interleaving CSVs, analysis blocks, and allocation certificates in exact Note order!)
# Each entry is (kind, sheet_name, description, rel_path), kind in {"csv", "block", "alloc_cert"}
SUPP_NOTES = [
    # Supplementary Note 1 (GEO survey)
    ("csv", "S1 survey series", "Supplementary Note 1: one traceable RNA time course per qualifying GEO series", "design-survey/results/arms.csv"),
    ("csv", "S1 survey summary", "Supplementary Note 1: schedule counts and descriptive proportions", "design-survey/results/arm-summary.csv"),
    ("csv", "S1 screening", "Supplementary Note 1: decisions for all 311 GEO records returned", "design-survey/results/arm-screen.csv"),
    ("csv", "S1 sample times", "Supplementary Note 1: sample IDs, assay evidence, strata and raw collection times", "design-survey/results/arm-samples.csv"),
    # Supplementary Note 2 (RPE1 geometry & U2OS)
    ("csv", "S2 acquisitions", "Supplementary Note 2: correlations across untreated RPE1 acquisitions", "rpe1-biology/results/acquisition-correlations.csv"),
    ("csv", "S2 dense slopes", "Supplementary Note 2: dense RPE1 axial slopes by window and acquisition", "rpe1-biology/results/dense-slopes.csv"),
    ("csv", "S2 common path", "Supplementary Note 2: common-path heterogeneous-pace model", "rpe1-biology/results/common-path-model.csv"),
    ("csv", "S2 path-pace", "Supplementary Note 2: reporter-path and pace counterfactuals", "rpe1-biology/results/path-pace-counterfactuals.csv"),
    ("csv", "S2 drug rates", "Supplementary Note 2: palbociclib-treated axial rates by window", "rpe1-biology/results/drug-rates.csv"),
    ("csv", "S2 drug two-condition", "Supplementary Note 2: treated versus untreated snapshot comparisons", "rpe1-biology/results/drug-two-condition.csv"),
    # Supplementary Note 3 (PPS theory, error bounds, curvature limits & minimax allocation)
    ("block", "S3 Schedule separation", "Supplementary Note 3: phase-profiled separation in three equal-budget schedules", "source-data/analysis-blocks/schedule-separation.json.gz"),
    ("block", "S3 Timing perturbations", "Supplementary Note 3: visit timing perturbations and angular tolerance", "source-data/analysis-blocks/timing-perturbations.json.gz"),
    ("block", "S3 Single visit moves", "Supplementary Note 3: equal-spacing alias and single-visit displacement", "source-data/analysis-blocks/single-visit-moves.json.gz"),
    ("block", "S3 Small timing changes", "Supplementary Note 3: local rival-rate refits under small single-visit shifts", "source-data/analysis-blocks/small-timing-changes.json.gz"),
    ("block", "S3 Branch exponents", "Supplementary Note 3: known-spectrum optimal binary exponents at gap pi", "source-data/analysis-blocks/branch-exponents.json.gz"),
    ("block", "S3 Tolerance and KL", "Supplementary Note 3: fraction of Gaussian KL retained under angular tolerance", "source-data/analysis-blocks/tolerance-and-kl.json.gz"),
    ("block", "S3 Spectrum refitting", "Supplementary Note 3: effect of refitting competing eigenvalues", "source-data/analysis-blocks/spectrum-refitting.json.gz"),
    ("block", "S3 Elliptical directions", "Supplementary Note 3: bounds on direction-only KL in elliptical populations", "source-data/analysis-blocks/elliptical-directions.json.gz"),
    # Supplementary Note 4 (Calibrated tests & confidence sets)
    ("csv", "S4 PLR validation", "Supplementary Note 4: profile-likelihood set coverage and exclusion", "achievability/results/plr-validation.csv"),
    ("csv", "S4 maximin power", "Supplementary Note 4: maximin invariant test power for 88 schedules", "achievability/results/maximin-power.csv"),
    ("csv", "S4 benchmark sets", "Supplementary Note 4: profile-likelihood sets in the four-visit benchmark", "achievability/results/benchmark-sets.csv"),
    ("block", "S4 Schedule validation", "Supplementary Note 4: validation across 88 three-visit schedules", "source-data/analysis-blocks/schedule-validation.json.gz"),
    ("block", "S4 Oracle counts", "Supplementary Note 4: closest-law power and minimum cell counts per visit", "source-data/analysis-blocks/oracle-counts.json.gz"),
    ("block", "S4 Gaussian power", "Supplementary Note 4: upper bound on exclusion for a simple Gaussian rival", "source-data/analysis-blocks/gaussian-power.json.gz"),
    # Supplementary Note 5 (Schedule design criteria & Gaussian benchmarks)
    ("csv", "S5 benchmark selections", "Supplementary Note 5 and Fig. 4: confirmatory selected schedules, allocations and planning risks", "design-benchmark/results/confirm-selected.csv"),
    ("csv", "S5 benchmark proxies", "Supplementary Note 5: Ziv-Zakai and interval-error planning proxies against simulated outcomes", "design-benchmark/results/proxy-vs-simulated.csv"),
    ("csv", "S5 benchmark floor", "Supplementary Note 5: every-estimator Bayes bounds", "design-benchmark/results/lower-bound-floor.csv"),
    ("block", "S5 Matched estimators", "Supplementary Note 5: matched-draw estimator comparison", "source-data/analysis-blocks/matched-estimators.json.gz"),
    ("block", "S5 Damping designs", "Supplementary Note 5: schedules selected across planning damping values", "source-data/analysis-blocks/damping-designs.json.gz"),
    ("block", "S5 Damping grid", "Supplementary Note 5: certified objective margins for the design search", "source-data/analysis-blocks/damping-grid.json.gz"),
    # Supplementary Note 6 (Destructive RPE1 replays & resolution condition)
    ("csv", "S6 planning contrasts", "Supplementary Note 6: paired schedule contrasts in untreated RPE1", "rpe1-destructive/results/prospective-schedule-contrasts.csv"),
    ("csv", "S6 resolution condition", "Supplementary Note 6: three-visit resolution condition across held-out replays", "pilot-light/results/resolution-condition.csv"),
    ("block", "S6 Three-visit replay", "Supplementary Note 6: observed-fluorescence schedule replay by origin and budget", "source-data/analysis-blocks/three-visit-replay.json.gz"),
    ("block", "S6 RPE1 Reference Fit", "Supplementary Note 6: reference slopes and constant-rate diagnostics", "source-data/analysis-blocks/rpe1-reference-fit.json.gz"),
    ("block", "S6 RPE1 candidate radii", "Supplementary Note 6: minimum angular tolerance admitting candidate slopes", "source-data/analysis-blocks/rpe1-candidate-radii.json.gz"),
    ("block", "S6 RPE1 windows", "Supplementary Note 6: RPE1 replay across all 13 six-hour windows", "source-data/analysis-blocks/rpe1-windows.json.gz"),
    # Supplementary Note 7 (Sparse-pilot planning & heterogeneous information)
    ("csv", "S7 SCN budget tolerance", "Supplementary Note 7: paired SCN replays by budget and tolerance", "seq-circadian/results/scn_budget_tolerance.csv"),
    ("csv", "S7 SCN weighted window", "Supplementary Note 7: SCN comparisons of PPS, weighted windows and Fisher info", "seq-circadian/results/weighted-window-comparison.csv"),
    ("csv", "S7 SCN paired replays", "Supplementary Note 7: SCN paired comparisons of PPS and normalized window", "seq-circadian/results/weighted-window-paired-replays.csv"),
    # Supplementary Note 8 (Palbociclib small-cohort calibration & certified allocations)
    ("csv", "S8 cohort bootstrap arcs", "Supplementary Note 8: 200 resampled palbociclib cohorts, studentized-bootstrap arcs", "drug-robustness/results/cohort-bootstrap-valid.csv"),
    ("csv", "S8 drug alloc replays", "Supplementary Note 8: paired 72-cell allocations at 30, 80 and 90 min", "drug-robustness/results/allocation-replays.csv"),
    ("csv", "S8 track influence", "Supplementary Note 8: leave-one-track-out allocation sensitivity", "drug-robustness/results/allocation-track-sensitivity.csv"),
    ("csv", "S8 drug robust alloc", "Supplementary Note 8: minimax robust allocation across recording mixtures", "drug-robustness/results/robust_prefix_allocation.csv"),
    ("csv", "S8 drug common ref", "Supplementary Note 2: dense treated-minus-control rate differences (30-90 min)", "extended-analyses/drug/common-window-references.csv"),
    ("alloc_cert", "S8 allocation certs", "Supplementary Note 8 and Supplementary Table 4: single-rival and continuous-band 72-cell allocation certificates", "allocation-certificates/allocation-certificates.csv"),
    # Supplementary Note 9 (Rotating means, batch invariance & transcriptomic readouts)
    ("csv", "S9 mean simulation", "Supplementary Note 9: rotating mean and visit-specific batch offsets", "model-extensions/results/mean-simulation-performance.csv"),
    ("csv", "S9 mean aliases", "Supplementary Note 9: alias summary with a rotating mean", "model-extensions/results/alias-summary.csv"),
    ("csv", "S9 channel gains", "Supplementary Note 9: axis error from unequal channel gains", "model-extensions/results/channel-gain-axis-error.csv"),
    ("csv", "S9 RPE1 mean", "Supplementary Note 9: RPE1 mean direction under additive offsets", "model-extensions/results/rpe1-mean-batch.csv"),
    ("csv", "S9 seq rate profiles", "Supplementary Note 9: circadian rate profiles from all collections", "seq-circadian/results/profiles.csv"),
    ("csv", "S9 seq planes", "Supplementary Note 9: circadian clock planes", "seq-circadian/results/planes.csv"),
    ("csv", "S9 gene mapping", "Supplementary Note 9: 97 input symbols and the 94 genes in the RPE1 matrix", "seq-rpe1/derived/cell-cycle-genes.csv"),
    ("csv", "S9 seq RPE1 agreement", "Supplementary Note 9: RPE1 expression plane versus FUCCI order", "seq-rpe1/results/plane-agreement.csv"),
    ("csv", "S9 seq RPE1 angle", "Supplementary Note 9: RPE1 plane angle by FUCCI position", "seq-rpe1/results/plane-angle-by-position.csv"),
    ("csv", "S9 seq RPE1 geometry", "Supplementary Note 9: RPE1 rotation and alignment by plane and window", "seq-rpe1/results/avatar-summary.csv"),
    ("csv", "S9 seq RPE1 cells", "Supplementary Note 9 and Supplementary Table 7: RPE1 RNA cell budgets", "seq-rpe1/results/cells-needed.csv"),
    ("csv", "S9 RNA phase prediction", "Supplementary Note 9: held-out plate fluorescence and phase prediction", "extended-analyses/readout/plate-phase.csv"),
    ("csv", "S9 RNA plate geometry", "Supplementary Note 9: held-out plate covariance-axis geometry", "extended-analyses/readout/plate-geometry.csv"),
    ("csv", "S9 RNA sector geometry", "Supplementary Note 9: sector-level covariance-axis geometry", "extended-analyses/readout/sector-geometry.csv"),
    # Supplementary Note 10 (Whole-domain localization & held-out animal liver)
    ("csv", "S10 SCN paired endpts", "Supplementary Note 10: paired differences in SCN whole-domain endpoints", "extended-analyses/scn/paired_endpoints.csv"),
    ("csv", "S10 SCN tolerance bands", "Supplementary Note 10: SCN schedule sensitivity to target and exclusion band", "extended-analyses/scn/band_sensitivity.csv"),
    ("csv", "S10 SCN pilot scores", "Supplementary Note 10: pilot criteria across all 220 SCN triples", "extended-analyses/scn/pilot_scores.csv"),
    ("csv", "S10 liver manifest", "Supplementary Note 10: mouse liver accessions, animals and depth", "extended-analyses/liver/liver-manifest.csv"),
    ("csv", "S10 liver schedules", "Supplementary Note 10: liver pilot scores and selections by split", "extended-analyses/liver/liver-schedules.csv.gz"),
    ("csv", "S10 liver fold endpts", "Supplementary Note 10: liver rule performance by training split", "extended-analyses/liver/liver-folds.csv.gz"),
    ("csv", "S10 liver clock moments", "Supplementary Note 10: per-mouse liver clock-plane moments", "extended-analyses/liver/liver-clock-moments.csv.gz"),
    ("csv", "S10 liver animal tests", "Supplementary Note 10: held-out liver endpoints per mouse tuple", "extended-analyses/liver/liver-animal-tests.csv.gz"),
    ("csv", "S10 liver phase rates", "Supplementary Note 10: pilot and held-out liver phase rates", "extended-analyses/liver/liver-rates.csv.gz"),
    # Supplementary Note 11 (Fixed-budget supplementary contrasts and splits)
    ("csv", "S11 RPE contrasts", "Supplementary Note 11: acquisition summaries and paired contrasts from joint forecast", "extended-analyses/fixed-budget/rpe-summary.csv"),
    ("csv", "S11 RPE paired draws", "Supplementary Note 11: discordant paired RPE1 replay counts", "extended-analyses/fixed-budget/rpe-pairs.csv"),
    ("csv", "S11 SCN paired draws", "Supplementary Note 11: discordant paired SCN replays", "extended-analyses/fixed-budget/scn-pairs.csv"),
    ("csv", "S11 liver splits", "Supplementary Note 11: fixed-budget liver designs by training split", "extended-analyses/fixed-budget/liver-folds.csv"),
    ("csv", "S11 liver animals", "Supplementary Note 11: fixed-budget held-out mouse outcomes", "extended-analyses/fixed-budget/liver-animals.csv.gz"),
    # Supplementary Note 12 (Cross-study validation across independent single-nucleus & whole-cell liver cohorts)
    ("csv", "S12 study contrasts", "Supplementary Note 12: paired schedule gains in independent liver cohorts", "extended-analyses/cross-study/study-pairs.csv"),
    ("csv", "S12 external reference", "Supplementary Note 12: disjoint six-time references and timestamp permutations", "extended-analyses/cross-study/reference-coherence.csv"),
    ("csv", "S12 study counts", "Supplementary Note 12: disjoint evaluation and reference cell counts per harvest", "extended-analyses/cross-study/holdout-counts.csv"),
    ("csv", "S12 GEO manifest", "Supplementary Note 12: external cohort accessions, checksums and cell counts", "extended-analyses/cross-study/raw-manifest.csv"),
    ("csv", "S12 frozen clock", "Supplementary Note 12: frozen GSE145197 depth regression and 18-gene loadings", "extended-analyses/cross-study/source-weights.csv"),
    ("csv", "S12 frozen-origin plans", "Supplementary Note 12: locked source-only designs for frozen-origin transfer", "extended-analyses/cross-study/frozen-designs.csv"),
    ("csv", "S12 offset-Wald plans", "Supplementary Note 12: locked source-only designs for offset-profiled Wald transfer", "extended-analyses/cross-study/offset-wald-designs.csv"),
    ("csv", "S12 Wald calibration", "Supplementary Note 12: Gaussian calibration of offset-profiled Wald margin test", "extended-analyses/cross-study/boundary-check.csv"),
    ("csv", "S12 harvest prediction", "Supplementary Note 12: aggregate MSE ratios at wholly withheld liver harvests", "extended-analyses/cross-study/library-prediction-summary.csv"),
]

ALL_ITEMS = (
    [("csv", s, d, p) for s, d, p in MAIN]
    + [("block", s, d, p) for s, d, p in SUPP_FIG1_BLOCKS]
    + [("csv", s, d, p) for s, d, p in SUPP_FIG2_CSVS]
    + [("csv", s, d, p) for s, d, p in SUPP_FIG3_CSVS]
    + SUPP_NOTES
)

IDENTIFIER_COLUMNS = {
    "unit_of_analysis", "train_prefix", "test_prefix", "omitted_track", "track", "filename_prefix", "group",
    "acquisition", "population", "path_from", "pace_from", "training", "evaluation", "treated",
    "raw_time", "control", "donor", "date", "omitted_target_date", "held_out", "mouse", "gsm",
}


def value(text, header=None):
    """Numbers as numbers; NaN as an empty cell; infinities as text."""
    if text in ("", None) or str(text).strip().lower() == "nan":
        return None
    if header in IDENTIFIER_COLUMNS:
        return text
    if str(text).strip().lower() in ("inf", "+inf", "-inf", "infinity", "-infinity"):
        return str(text).strip()
    try:
        return int(text)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            return text


def read_rows(path, sheet_name=None):
    path = PAPER / path
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            rows = list(csv.reader(stream))
    else:
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.reader(stream))
    return rows


def add_csv(book, sheet, description, path):
    rows = read_rows(path, sheet)
    ws = book.create_sheet(sheet[:31])
    ws.append([description])
    source_note = path
    if sheet == "Fig2e cycles":
        source_note += ". Track identifiers are original label-file stems in Zenodo v3, DOI 10.5281/zenodo.14987478."
    ws.append([source_note])
    ws.append(rows[0])
    ws.freeze_panes = "A4"
    for row in rows[1:]:
        ws.append([value(v, h) for h, v in zip(rows[0], row, strict=True)])
    ws["A1"].font = Font(bold=True, color="19445A")
    for cell in ws[3]:
        cell.font = Font(bold=True)
    return ws.max_row


def block_rows(path):
    with gzip.open(PAPER / path, "rt", encoding="utf-8") as source:
        return json.load(source)


def main(destination=TARGET):
    book = Workbook()
    book.properties.creator = None
    book.properties.lastModifiedBy = None
    book.properties.title = "Source Data: Phase-profiled separation resolves temporal aliasing and optimizes sampling design for cyclic single-cell time courses"
    book.calculation.calcMode = "autoNoTable"
    book.calculation.iterate = True
    book.calculation.iterateCount = 100
    book.calculation.iterateDelta = 0.001
    index = book.active
    index.title = "Index"
    index.append(["Sheet", "Content", "Source file (relative to reproduction/ after assembly)", "Last worksheet row"])
    for cell in index[1]:
        cell.font = Font(bold=True)

    csv_sheets = []
    for kind, sheet, description, path in ALL_ITEMS:
        if kind == "csv":
            n = add_csv(book, sheet, description, path)
            csv_sheets.append(sheet[:31])
            index.append([sheet[:31], description, path, n])
        elif kind == "block":
            ws = book.create_sheet(sheet[:31])
            for row in block_rows(path):
                ws.append(row)
            ws["A1"].font = Font(bold=True, color="19445A")
            index.append([sheet[:31], description, path, ws.max_row])
        elif kind == "alloc_cert":
            note = book.create_sheet(sheet[:31])
            for i, row in enumerate(read_rows(path), start=1):
                note.append([value(v) for v in row])
                if i in (1, 3, 8, 17):
                    for c in note[i]:
                        if c.value is not None:
                            c.font = Font(bold=True, color="19445A") if i == 1 else Font(bold=True)
            for label, width in zip("ABCDEFGH", [55, 18, 18, 18, 22, 22, 22, 55]):
                note.column_dimensions[label].width = width
            index.append([sheet[:31], description, path, note.max_row])

    index.column_dimensions["D"].width = 22
    index.freeze_panes = "A2"
    index.auto_filter.ref = index.dimensions
    index.column_dimensions["A"].width = 34
    index.column_dimensions["B"].width = 92
    index.column_dimensions["C"].width = 70
    for row in index.iter_rows(min_row=2):
        name_cell = row[0]
        name_cell.hyperlink = Hyperlink(ref=name_cell.coordinate,
                                        location="'" + name_cell.value.replace("'", "''") + "'!A1",
                                        display=name_cell.value)
        name_cell.font = Font(color="19445A", underline="single")
        row[1].alignment = Alignment(wrap_text=True, vertical="center")
        row[2].alignment = Alignment(wrap_text=True, vertical="center")
        index.row_dimensions[name_cell.row].height = 30

    for name in csv_sheets:
        sheet = book[name]
        sheet["A1"].font = Font(bold=True, color="19445A")
        sheet["A1"].fill = PatternFill()
        sampled_rows = min(sheet.max_row, 29)
        for col, cell in enumerate(sheet[3], 1):
            header_length = len(str(cell.value or ""))
            samples = (sheet.cell(row, col).value for row in range(4, sampled_rows + 1))
            width = max([min(42, header_length + 3)] +
                        [min(len(v) + 2, 38) if isinstance(v, str) else 14 for v in samples])
            sheet.column_dimensions[get_column_letter(col)].width = max(width, 12)
            cell.alignment = Alignment(wrap_text=True, vertical="center")
        sheet.row_dimensions[3].height = 34
        if name == "Fig6e six settings":
            for column, width in {"A":54, "C":55, "F":48, "G":26, "H":18}.items():
                sheet.column_dimensions[column].width = width
        if name.startswith("S1 "):
            import textwrap
            for col, header in enumerate(sheet[3], 1):
                if header.value in {"arm","stratum","title","sample_title","children","decision","raw_time",
                                    "measure","taxon","times_h"}:
                    width = 62 if header.value != "raw_time" else 36
                    sheet.column_dimensions[get_column_letter(col)].width = width
                    for row in range(4, sheet.max_row+1):
                        cell = sheet.cell(row,col)
                        cell.alignment = Alignment(wrap_text=True, vertical="center")
                        lines = len(textwrap.wrap(str(cell.value or ""), int(width*.84)))
                        rd = sheet.row_dimensions[row]
                        rd.height = max(rd.height or 16, 16*lines)


    temporary = destination.with_suffix(".tmp.xlsx")
    try:
        book.save(temporary)
        book.close()
        check(temporary)
        temporary.replace(destination)
    finally:
        book.close()
        temporary.unlink(missing_ok=True)


def check(path=TARGET):
    from math import isclose

    book = load_workbook(path, read_only=True, data_only=True)
    try:
        index = list(book["Index"].values)[1:]
        if [r[0] for r in index] != book.sheetnames[1:]:
            raise ValueError("The worksheet index and actual worksheet order differ.")
        names = [str(row[0]).casefold() for row in index]
        if len(names) != len(set(names)):
            raise ValueError("The index contains duplicate worksheet titles.")
        for row, item in zip(index, ALL_ITEMS, strict=True):
            name, description, source, last_row = row
            _, expected_name, expected_description, expected_source = item
            if (name, description, source) != (expected_name[:31], expected_description, expected_source):
                raise ValueError(f"Index metadata differ for {name}.")
            if not (PAPER / source).is_file():
                raise FileNotFoundError(f"Source listed for {name} is absent: {source}")
            if book[name].max_row != last_row:
                raise ValueError(f"Index row count differs for {name}.")
        csv_count = block_count = 0
        for kind, sheet, _, source_path in ALL_ITEMS:
            if kind == "csv":
                csv_count += 1
                rows = list(book[sheet[:31]].values)[2:]
                expected = read_rows(source_path, sheet)
                if list(rows[0]) != expected[0] or len(rows) != len(expected):
                    raise ValueError(f"CSV header or row count differs for {sheet}.")
                for i, (actual, wanted) in enumerate(zip(rows[1:], expected[1:], strict=True), start=4):
                    for h, x, y in zip(expected[0], actual, wanted, strict=True):
                        y = value(y, h)
                        if isinstance(y, float):
                            equal = isinstance(x, (float, int)) and isclose(x, y, abs_tol=1e-12, rel_tol=1e-12)
                        else:
                            equal = x == y
                        if not equal:
                            raise ValueError(f"{sheet}, row {i}, {h}: expected {y!r}, found {x!r}.")
            elif kind == "block":
                block_count += 1
                for number, (expected, actual) in enumerate(zip(block_rows(source_path), book[sheet[:31]].values, strict=True), 1):
                    for original, published in zip(expected, actual, strict=True):
                        if original == published:
                            continue
                        if (isinstance(original, (float, int)) and isinstance(published, (float, int))
                                and isclose(original, published, abs_tol=1e-12, rel_tol=1e-12)):
                            continue
                        raise ValueError(f"{sheet}, row {number}: expected {original!r}, found {published!r}")
            elif kind == "alloc_cert":
                note = list(book[sheet[:31]].values)
                for written, wanted in zip(note, read_rows(source_path), strict=True):
                    trimmed = list(written)
                    while trimmed and trimmed[-1] is None:
                        trimmed.pop()
                    if len(trimmed) != len(wanted) or any(
                        (not isclose(a, value(b), abs_tol=1e-12, rel_tol=1e-12) if isinstance(a, (int, float)) else a != value(b))
                        for a, b in zip(trimmed, wanted)
                    ):
                        raise ValueError(f"{sheet}: source and packed workbook differ.")
        ids = (r[1] for r in book["Fig2e cycles"].iter_rows(min_row=4, values_only=True))
        labels = list(ids)
        if not all(isinstance(s, str) for s in labels) or len(set(labels)) != len(labels):
            raise ValueError("Source track identifiers do not uniquely identify the rows.")
        print(f"Verified {len(book.sheetnames)} worksheets, all {csv_count} CSV-backed sheets, "
              f"{block_count} analysis blocks, the allocation table, the worksheet index, and {len(labels)} unique track labels.")
    finally:
        book.close()


if __name__ == "__main__":
    main()
