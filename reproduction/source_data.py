"""Build Source-Data.xlsx: one or more sheets per figure, each copied from the CSV that the
figure script reads, plus the supplementary tables. Every sheet is checked against its CSV.

    python source_data.py
"""
import csv
import gzip
import sys
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill

csv.field_size_limit(sys.maxsize if sys.maxsize < 2**31 else 2**31 - 1)
PAPER = Path(__file__).resolve().parent
TARGET = PAPER / "Source-Data.xlsx"

MAIN = [  # (sheet, description, csv)
    ("Fig1 cd", "Fig. 1c,d: separation curves and cells per collection (RPE1 pilot elongation)", "concept-figure/concept-source-data.csv"),
    ("Fig2ab summary", "Fig. 2a,b: covariance axis against direction of mean progression, by acquisition", "rpe1-biology/results/axis-tangent-summary.csv"),
    ("Fig2ab curves", "Fig. 2a,b: axis and progression direction by age", "rpe1-biology/results/axis-tangent-curves.csv"),
    ("Fig2c strata", "Fig. 2c: G1 tertiles within acquisitions", "rpe1-biology/results/within-acquisition-strata.csv"),
    ("Fig2c acquisitions", "Fig. 2c: rates, G1 and cycle durations by acquisition", "rpe1-biology/results/acquisition-summary.csv"),
    ("Fig2c rescaling", "Fig. 2c: exact effect of uniform slowing", "rpe1-biology/results/time-rescaling-calibration.csv"),
    ("Fig2d drug axis", "Fig. 2d: axis and anisotropy of untreated and drug-treated cells", "rpe1-biology/results/drug-dense-curves.csv"),
    ("Fig2e cycles", "Fig. 2e: per-track cycle and G1 markers", "rpe1-biology/results/track-markers.csv"),
    ("Fig2f information", "Fig. 2f: angular information per cell by age", "rpe1-biology/results/information-profiles.csv"),
    ("Fig3a gap", "Fig. 3a: exclusion against closest-law divergence, 88 schedules", "achievability/results/gap-decomposition.csv"),
    ("Fig3b curves", "Fig. 3b: exclusion against cells per visit", "achievability/results/cell-count-curves.csv"),
    ("Fig3c counts", "Fig. 3c: cells per visit for 80% and 90% exclusion", "achievability/results/cell-counts.csv"),
    ("Fig3 KL80", "Fig. 3: divergence needed for 80% exclusion by procedure", "achievability/results/kl-for-80.csv"),
    ("Fig4 plotted", "Fig. 4: values plotted in panels a, b and d, e", "figures-main/fig4-source-data.csv"),
    ("Fig4a performance", "Fig. 4a: confirmatory four-visit benchmark, all rules and budgets", "design-benchmark-v2/results/confirm-performance.csv"),
    ("Fig4b contrasts", "Fig. 4b: paired contrasts of PPS rules against alternatives", "design-benchmark-v2/results/confirm-paired-contrasts.csv"),
    ("Fig4de RPE1-calibrated", "Fig. 4d,e: RPE1-calibrated three-visit design (confirmatory)", "design-benchmark-v2/results/confirm-config-b-performance.csv"),
    ("Fig4e floor", "Fig. 4e: every-estimator Bayes bound of the best schedule", "design-benchmark-v2/results/config-b-lower-bound-floor.csv"),
    ("Fig5ab destructive", "Fig. 5a,b: destructive and with-replacement replays", "rpe1-destructive/results/destructive-summary.csv"),
    ("Fig5b gold", "Fig. 5b,f: gold-standard slopes and curvature", "rpe1-destructive/results/destructive-gold.csv"),
    ("Fig5c sync", "Fig. 5c: synchronization error", "rpe1-destructive/results/sync-error-summary.csv"),
    ("Fig5d predictions", "Fig. 5d: pilot predictions and observed outcomes", "rpe1-destructive/results/prospective-predictions.csv"),
    ("Fig5d calibration", "Fig. 5d: calibration of pilot predictions", "rpe1-destructive/results/prospective-calibration.csv"),
    ("Fig5e calibrated sets", "Fig. 5e: Wald, bootstrap and tolerance-widened sets", "rpe1-destructive/results/calibrated-summary.csv"),
    ("Fig6 plotted", "Fig. 6: values plotted in panels a-f", "figures-main/fig6-source-data.csv"),
    ("Fig6ab planning sources", "Fig. 6a,b: planning sources by acquisition, origin, budget and tolerance", "pilot-light/results/ladder-rules.csv"),
    ("Fig6a tolerance-aware", "Fig. 6a: plans including the declared tolerance", "pilot-light/results/ladder-tolerance-aware.csv"),
    ("Fig6c intervals", "Fig. 6c: coverage of pilot-bootstrap and held-out empirical residual intervals", "pilot-light/results/conformal-intervals.csv"),
    ("Fig6f six settings", "Fig. 6f: equal spacing, weight-blind optima with tied twins and PPS in six settings", "pilot-light/results/rule-comparison.csv"),
    ("Fig7 plotted", "Fig. 7: values plotted in panels a-e", "figures-main/fig7-source-data.csv"),
    ("Fig7bc calibrated sets", "Fig. 7b,c: palbociclib designs, bootstrap-calibrated profile-likelihood sets", "drug-robustness/results/plr-bootstrap.csv"),
    ("Fig7b arcs", "Fig. 7b: palbociclib designs by cells per visit and arc construction", "drug-robustness/results/power-curves.csv"),
    ("Fig7abc window twins", "Fig. 7a-c: tied twins of the unweighted spectral window", "drug-robustness/results/window-twins.csv"),
    ("Fig7d cohort bootstrap", "Fig. 7d: 200 resampled cohorts, profile-likelihood sets", "drug-robustness/results/cohort-bootstrap-plr.csv"),
    ("Fig7 cohort bootstrap arcs", "Supplementary Note 11: 200 resampled cohorts, studentized-bootstrap arcs", "drug-robustness/results/cohort-bootstrap-valid.csv"),
    ("Fig7e arc validity", "Fig. 7e: retention and exclusion by arc construction", "drug-robustness/results/arc-validity.csv"),
    ("Fig8a SCN collections", "Fig. 8a: SCN collection means and covariance axes in the pilot clock plane", "seq-circadian/results/collections.csv"),
    ("Fig8a rates", "Fig. 8a: rates from all collections by dataset and plane", "seq-circadian/results/rates.csv"),
    ("Fig8b destructive replays", "Fig. 8b: destructive replays of named schedules (SCN neurons)", "seq-circadian/results/design-named.csv"),
    ("Fig8c predictions", "Fig. 8c: pilot predictions and destructive replays, every schedule and budget", "seq-circadian/results/design-replays.csv.gz"),
    ("Fig8c calibration", "Fig. 8c: calibration of the pilot predictions", "seq-circadian/results/design-calibration.csv"),
    ("Fig8d fly plates", "Fig. 8d: dispersion between replicate fly plates", "seq-circadian/results/fly-plate-dispersion.csv"),
    ("Fig8e RPE1 plane", "Fig. 8e: transcriptome-only plane of 5,422 RPE1-FUCCI cells", "seq-rpe1/derived/plane-coordinates.csv.gz"),
    ("Fig8f information", "Fig. 8f: angular information per cell by age and plane", "seq-rpe1/results/avatar-profiles.csv"),
    ("Fig8g predictions", "Fig. 8g: predicted success against sequenced cells per collection", "seq-rpe1/results/predictions.csv"),
    ("Fig8g replays", "Fig. 8g: destructive replays of sequenced collections", "seq-rpe1/results/replays.csv"),
    ("Fig9b nomogram", "Fig. 9b: cells per collection against divergence per cell", "figures-main/fig9-source-data.csv"),
]
SUPP = [
    ("S benchmark dev", "Supplementary Note 3: four-visit benchmark, development stream, all rules", "design-benchmark-v2/results/performance.csv"),
    ("S benchmark selections", "Supplementary Note 3: selected schedules and criterion values", "design-benchmark-v2/results/selected-schedules.csv"),
    ("S benchmark proxies", "Supplementary Note 3: planning risks against simulated outcomes", "design-benchmark-v2/results/proxy-vs-simulated.csv"),
    ("S benchmark floor", "Supplementary Note 3: every-estimator Bayes bounds", "design-benchmark-v2/results/lower-bound-floor.csv"),
    ("S config B dev", "Supplementary Note 3: RPE1-calibrated design, development stream", "design-benchmark-v2/results/config-b-performance.csv"),
    ("S PLR validation", "Supplementary Note 2: profile-likelihood set coverage and exclusion", "achievability/results/plr-validation.csv"),
    ("S maximin power", "Supplementary Note 2: maximin power for 88 schedules", "achievability/results/maximin-power.csv"),
    ("S PLR plug-in", "Supplementary Note 2: plug-in profile-likelihood set", "achievability/results/plr-plugin.csv"),
    ("S benchmark sets", "Supplementary Note 2: profile-likelihood sets in the four-visit benchmark", "achievability/results/benchmark-sets.csv"),
    ("S mean simulation", "Supplementary Note 4: rotating mean and batch offsets", "model-extensions/results/mean-simulation-performance.csv"),
    ("S mean aliases", "Supplementary Note 4: alias summary with a rotating mean", "model-extensions/results/alias-summary.csv"),
    ("S channel gains", "Supplementary Note 4: axis error from unequal channel gains", "model-extensions/results/channel-gain-axis-error.csv"),
    ("S RPE1 mean", "Supplementary Note 4: RPE1 mean direction under offsets", "model-extensions/results/rpe1-mean-batch.csv"),
    ("S learned planes", "Supplementary Note 4: inference on learned planes", "model-extensions/results/highdim-performance.csv"),
    ("S planning contrasts", "Supplementary Note 5: paired schedule contrasts", "rpe1-destructive/results/prospective-schedule-contrasts.csv"),
    ("S tolerance logic", "Supplementary Note 5: pilot tolerance margin and outcomes", "rpe1-destructive/results/prospective-tolerance-logic.csv"),
    ("S middle-visit scan", "Supplementary Note 5: predicted success by middle visit", "rpe1-destructive/results/prospective-middle-scan.csv"),
    ("S acquisitions", "Supplementary Note 6: correlations across acquisitions", "rpe1-biology/results/acquisition-correlations.csv"),
    ("S dense slopes", "Supplementary Note 6: dense slopes by window and acquisition", "rpe1-biology/results/dense-slopes.csv"),
    ("S common path", "Supplementary Note 6: common-path model", "rpe1-biology/results/common-path-model.csv"),
    ("S path-pace", "Supplementary Note 6: path and pace counterfactuals", "rpe1-biology/results/path-pace-counterfactuals.csv"),
    ("S drug rates", "Supplementary Note 6: drug-treated rates by window", "rpe1-biology/results/drug-rates.csv"),
    ("S drug two-condition", "Supplementary Note 6: two-condition snapshots", "rpe1-biology/results/drug-two-condition.csv"),
    ("S seq rate profiles", "Supplementary Note 8A: rate profiles from all collections", "seq-circadian/results/profiles.csv"),
    ("S seq planes", "Supplementary Note 8A: clock planes", "seq-circadian/results/planes.csv"),
    ("S seq single plate", "Supplementary Note 8A: one fly plate per time", "seq-circadian/results/fly-single-plate.csv"),
    ("S seq RPE1 agreement", "Supplementary Note 8B: expression plane against FUCCI order", "seq-rpe1/results/plane-agreement.csv"),
    ("S seq RPE1 angle", "Supplementary Note 8B: plane angle by FUCCI position", "seq-rpe1/results/plane-angle-by-position.csv"),
    ("S seq RPE1 geometry", "Supplementary Note 8B: rotation and alignment by plane and window", "seq-rpe1/results/avatar-summary.csv"),
    ("S seq RPE1 cells", "Supplementary Note 8B: cells per collection needed", "seq-rpe1/results/cells-needed.csv"),
    ("S survey series", "Supplementary Note 9: classified GEO series", "design-survey/results/series.csv"),
    ("S survey summary", "Supplementary Note 9: schedule classes", "design-survey/results/summary.csv"),
    ("S drug designs delta", "Supplementary Note 6: drug-treated designs, delta-method arcs", "rpe1-biology/results/drug-designs.csv"),
    ("S drug replays delta", "Supplementary Note 6: destructive replays, 24 cells, delta-method arcs", "rpe1-biology/results/drug-destructive-replay.csv"),
    ("S drug cells delta", "Supplementary Note 6: exclusion by cells per visit, with-replacement resampling", "rpe1-biology/results/drug-design-achievable.csv"),
    ("S planning middle scan", "Supplementary Note 11: every middle visit, tolerance and acquisition", "pilot-light/results/ladder-middle-scan.csv"),
    ("S history forecasts", "Supplementary Note 11: outcome forecasts from the other acquisitions", "pilot-light/results/ladder-historical-predictions.csv"),
    ("S decision accuracy", "Supplementary Note 11: decision accuracy of pilot predictions", "pilot-light/results/decision-accuracy.csv"),
    ("S SCN pilot size", "Supplementary Note 11: SCN pilot size and weight-blind schedules", "pilot-light/results/scn-pilot-size.csv"),
    ("S drug crossfit", "Supplementary Note 11: cross-fitted palbociclib designs", "drug-robustness/results/crossfit.csv"),
    ("S drug bootstrap delta", "Supplementary Note 11: cohort bootstrap with delta-method arcs", "drug-robustness/results/cohort-bootstrap.csv"),
    ("S robust allocation", "Supplementary Note 11: relaxation-robust allocation, confirmatory outcomes", "design-benchmark-v2/results/robust-allocation-performance.csv"),
    ("S robust alloc contrasts", "Supplementary Note 11: paired contrasts of robust allocation", "design-benchmark-v2/results/robust-allocation-contrasts.csv"),
    ("S robust alloc selected", "Supplementary Note 11: selected robust allocations", "design-benchmark-v2/results/robust-allocation-selected.csv"),
    ("S time rescaling", "Supplementary Note 11: readout rates under uniform slowing", "seq-rpe1/results/time-rescaling.csv"),
    ("S PL tolerance-aware", "Supplementary Note 11: tolerance-aware profile-likelihood and Wald sets, untreated RPE1 destructive replays", "pilot-light/results/plr-tolerance.csv"),
    ("S PL tolerance budget", "Supplementary Note 11: cells per visit for 80% dual exclusion, profile-likelihood versus Wald sets", "pilot-light/results/plr-tolerance-budget.csv"),
    ("S slowing factor", "Supplementary Note 11: reference-matched slowing factor, transcriptomic emulation", "seq-rpe1/results/slowing-factor.csv"),
    ("S slowing factor plan", "Supplementary Note 11: schedules and Fisher information about the slowing factor", "seq-rpe1/results/slowing-factor-plan.csv"),
    ("S SCN noise-aware tolerance", "Supplementary Note 11: common versus noise-aware per-collection tolerance, SCN pilots", "pilot-light/results/scn-pilot-tolerance.csv"),
    ("S robust middle visit", "Supplementary Note 11: tolerance-robust middle-visit rules", "pilot-light/results/ladder-robust.csv"),
]

# Supplementary sheets from source-data/supp-foundational-tables.xlsx mapped to current numbering.
FOUNDATIONAL_META = {
    "Figure 2": ("S Fig 1 separation", "Supplementary Fig. 1: phase-profiled separation in three equal-budget schedules"),
    "Figure 3": ("S Fig 2 validation", "Supplementary Fig. 2: validation across 88 three-visit schedules"),
    "Figure 4": ("S Fig 3c timing", "Supplementary Fig. 3c: four-visit schedule comparison under single-metric criteria"),
    "Figure 4ab": ("S Fig 3ab timing", "Supplementary Fig. 3a,b: visit timing perturbations and angular tolerance"),
    "Figure 5": ("S Fig 14 sensitivity", "Supplementary Fig. 14: window-origin and tolerance sensitivity analyses in RPE1"),
    "Table S1": ("S Table 1 free eig", "Supplementary Table 1: effect of refitting competing eigenvalues"),
    "Table S2": ("S Table 4 estimators", "Supplementary Table 4: matched-draw estimator comparison"),
    "Table S3": ("S Table 19 1h angles", "Supplementary Table 19: one-hour covariance-axis changes in untreated RPE1"),
    "Table S4": ("S Table 20 3visit", "Supplementary Table 20: observed-fluorescence schedule replay by origin and budget"),
    "RPE1 Dense Axes": ("S RPE1 Dense Axes", "Supplementary Fig. 15: dense framewise reference and held-out axes"),
    "RPE1 Reference Fit": ("S RPE1 Reference Fit", "Supplementary Note 5B: reference slopes and constant-rate diagnostics"),
    "Single visit moves": ("S Single visit moves", "Supplementary Note 3: equal-spacing alias and least-separated remote rival"),
    "Small timing changes": ("S Small timing changes", "Supplementary Note 3: local rival-rate refits under small single-visit shifts"),
    "Branch exponents": ("S Branch exponents", "Supplementary Note 1: known-spectrum optimal binary exponents at gap pi"),
    "Tolerance and KL": ("S Tolerance and KL", "Supplementary Note 1: fraction of Gaussian KL retained under angular tolerance"),
    "RPE1 candidate radii": ("S RPE1 candidate radii", "Supplementary Note 5B: minimum angular tolerance admitting candidate slopes"),
    "RPE1 margin resamples": ("S RPE1 margin resamples", "Supplementary Note 5B: whole-track resampling of three-candidate angular margins"),
    "RPE1 archive transfer": ("S RPE1 archive transfer", "Supplementary Fig. 16: cross-strata transfer of fixed RPE1 reference slopes"),
    "RPE1 transfer fits": ("S RPE1 transfer fits", "Supplementary Note 5B: dense fits by RPE1 filename group and window origin"),
    "Oracle counts": ("S Oracle counts", "Supplementary Note 1: closest-law power and minimum cell counts per visit"),
    "Elliptical directions": ("S Elliptical directions", "Supplementary Note 1: bounds on direction-only KL in elliptical populations"),
    "U2OS phase composition": ("S U2OS phase composition", "Supplementary Fig. 21: within-phase and between-phase covariance in U2OS"),
    "U2OS reference": ("S U2OS reference", "Supplementary Note 7: U2OS slope, eigengap, residual and leave-one-out checks"),
    "U2OS dense axes": ("S U2OS dense axes", "Supplementary Fig. 21: U2OS framewise covariance axes"),
    "U2OS split": ("S U2OS split", "Supplementary Note 7: U2OS track assignments to disjoint subsets"),
    "RPE1 windows": ("S RPE1 windows", "Supplementary Note 5B: RPE1 replay across all 13 six-hour windows"),
    "RPE1 window fits": ("S RPE1 window fits", "Supplementary Note 5B: linear and quadratic fits by window and reference half"),
    "Axis tolerance": ("S Axis tolerance", "Supplementary Note 5B: joint counts by angular tolerance, schedule and origin"),
    "Gaussian power": ("S Gaussian power", "Supplementary Note 1: upper bound on exclusion for a simple Gaussian rival"),
    "Damping designs": ("S Damping designs", "Supplementary Note 3: schedules selected across planning damping values"),
    "Damping errors": ("S Damping errors", "Supplementary Note 3: large errors and MSE across planning and fitting choices"),
    "Damping contrasts": ("S Damping contrasts", "Supplementary Note 3: matched-draw contrasts across damping choices"),
    "Damping grid": ("S Damping grid", "Supplementary Note 3: certified objective margins for the design search"),
}
DROPPED = {"Figure 1"}


IDENTIFIER_COLUMNS = {"train_prefix", "test_prefix", "omitted_track", "track", "filename_prefix", "group", "acquisition", "population", "path_from", "pace_from"}
NOTE12_PATH = "allocation-certificates/note12-allocation.csv"
EXTENDED_TABLES = [
    ("S drug allocation replays", "Supplementary Note 12: paired equal-budget allocations in the same 73 treated tracks",
     "drug-robustness/results/allocation-replays.csv"),
    ("S track influence", "Supplementary Note 12: leave one treated track out and refit the information weights at all three collection ages",
     "drug-robustness/results/allocation-track-sensitivity.csv"),
    ("S drug prefix transfer", "Supplementary Note 12: selecting a three-visit allocation on one treated filename prefix and scoring it on the other",
     "drug-robustness/results/prefix_allocation.csv"),
    ("S drug robust allocation", "Supplementary Note 12: allocation scores under two archived information profiles; denominator is equal allocation",
     "drug-robustness/results/robust_prefix_allocation.csv"),
    ("S SCN budget and tolerance", "Supplementary Note 11: paired SCN replay by cell budget and angular tolerance",
     "seq-circadian/results/scn_budget_tolerance.csv"),
    ("S SCN pilot information", "Fig. 6d: per-neuron planning weights in the 20% pilot",
     "seq-circadian/results/planning-mean-information.csv"),
    ("S SCN weighted window", "SCN schedule comparisons using pilot weights, normalized windows and Fisher information",
     "seq-circadian/results/weighted-window-comparison.csv"),
    ("S SCN paired replays", "SCN paired comparisons of absolute separation and normalized weighted windows",
     "seq-circadian/results/weighted-window-paired-replays.csv"),
    ("S resolution condition", "Supplementary Note 5, Proposition S8: three-visit resolution condition on every held-out destructive replay",
     "pilot-light/results/resolution-condition.csv"),
    ("S pivot tolerance sets", "Supplementary Note 11, Proposition S9: pivot-calibrated tolerance-aware sets and population margins",
     "pilot-light/results/pivot-tolerance.csv"),
    ("S tolerance theory numbers", "Supplementary Notes 5 and 11: quantities quoted for Propositions S8 and S9",
     "pilot-light/results/tolerance-theory-key-numbers.csv"),
    ("S SCN noise-aware named", "Supplementary Note 11: named SCN triples with no, declared and noise-aware tolerances",
     "pilot-light/results/scn-noise-aware-named.csv"),
]
NOTE12_NAME = "S Note 12 allocation"
NOTE12_TITLE = "Supplementary Note 12: single-rival and continuous-band cell allocation"


def value(text, header=None):
    """Numbers as numbers; NaN as an empty cell; infinities as text (Excel stores neither)."""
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


def read_rows(path):
    path = PAPER / path
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            return list(csv.reader(stream))
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


def add_csv(book, sheet, description, path):
    rows = read_rows(path)
    ws = book.create_sheet(sheet[:31])
    ws.append([description])
    source_note = path
    if sheet == "Fig2e cycles":
        source_note += ". Track identifiers are original label-file stems in Zenodo v3, DOI 10.5281/zenodo.14987478."
    ws.append([source_note])
    ws.append(rows[0])
    for row in rows[1:]:
        ws.append([value(v, h) for h, v in zip(rows[0], row, strict=True)])
    ws["A1"].font = Font(bold=True, color="FFFFFF")
    ws["A1"].fill = PatternFill("solid", fgColor="19445A")
    for cell in ws[3]:
        cell.font = Font(bold=True)
    return ws.max_row


def update_foundational_label(name, description, row, index):
    if index == 0:
        row[0] = description
    elif name == "S Fig 3c timing" and index == 1:
        row[0] = row[0].replace("sheet Figure 4ab", "sheet S Fig 3ab timing")
    elif name == "S Table 4 estimators" and index in (1, 3):
        row[0] = row[0].replace("Table S2", "Supplementary Table 4")


def main(destination=TARGET):
    book = Workbook()
    index = book.active
    index.title = "Index"
    index.append(["Sheet", "Content", "Source file in the code bundle", "Last worksheet row"])
    for cell in index[1]:
        cell.font = Font(bold=True)
    for sheet, description, path in MAIN + SUPP:
        n = add_csv(book, sheet, description, path)
        index.append([sheet[:31], description, path, n])
    old = load_workbook(PAPER / "source-data" / "supp-foundational-tables.xlsx", read_only=True, data_only=True)
    for ws in old:
        if ws.title in DROPPED:
            continue
        meta = FOUNDATIONAL_META.get(ws.title)
        name = (meta[0] if meta else "S " + ws.title)[:31]
        desc = meta[1] if meta else f"Supplementary table '{ws.title}'"
        new = book.create_sheet(name)
        rows = 0
        for r_idx, row in enumerate(ws.iter_rows(values_only=True)):
            row_list = list(row)
            update_foundational_label(name, desc, row_list, r_idx)
            new.append(row_list)
            rows += 1
        new["A1"].font = Font(bold=True, color="FFFFFF")
        new["A1"].fill = PatternFill("solid", fgColor="19445A")
        index.append([name, desc,
                      "source-data/supp-foundational-tables.xlsx (Supplementary Notes 1-3, 5B and 7)", rows])
    old.close()
    for sheet, description, path in EXTENDED_TABLES:
        last = add_csv(book, sheet, description, path)
        index.append([sheet, description, path, last])
    note = book.create_sheet(NOTE12_NAME)
    for i, row in enumerate(read_rows(NOTE12_PATH), start=1):
        note.append([value(v) for v in row])
        if i in (1, 3, 8, 17):
            for c in note[i]:
                if c.value is not None:
                    c.font = Font(bold=True, color="FFFFFF") if i == 1 else Font(bold=True)
                    if i == 1:
                        c.fill = PatternFill("solid", fgColor="19445A")
    for label, width in zip("ABCDEFGH", [55, 18, 18, 18, 22, 22, 22, 55]):
        note.column_dimensions[label].width = width
    index.append([NOTE12_NAME, NOTE12_TITLE, NOTE12_PATH, note.max_row])
    index.column_dimensions["D"].width = 22
    index.column_dimensions["A"].width = 26
    index.column_dimensions["B"].width = 90
    index.column_dimensions["C"].width = 70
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
        for name, _, _, last_row in index:
            if book[name].max_row != last_row:
                raise ValueError(f"Index row count differs for {name}.")
        for sheet, _, source_path in MAIN + SUPP + EXTENDED_TABLES:
            rows = list(book[sheet].values)[2:]
            expected = read_rows(source_path)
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
        foundation = load_workbook(PAPER / "source-data" / "supp-foundational-tables.xlsx",
                                   read_only=True, data_only=True)
        try:
            for source in foundation:
                if source.title in DROPPED:
                    continue
                name, description = FOUNDATIONAL_META[source.title]
                for i, (original, published) in enumerate(zip(source.values, book[name].values, strict=True)):
                    expected = list(original)
                    update_foundational_label(name, description, expected, i)
                    if any(a != b and not (isinstance(a, (int, float)) and isinstance(b, (int, float)) and
                                           isclose(a, b, abs_tol=1e-12, rel_tol=1e-12))
                           for a, b in zip(expected, published, strict=True)):
                        raise ValueError(f"{name}, row {i+1}: foundational source values differ.")
        finally:
            foundation.close()
        note = list(book[NOTE12_NAME].values)
        for written, wanted in zip(note, read_rows(NOTE12_PATH), strict=True):
            trimmed = list(written)
            while trimmed and trimmed[-1] is None:
                trimmed.pop()
            if len(trimmed) != len(wanted) or any(
                (not isclose(a, value(b), abs_tol=1e-12, rel_tol=1e-12) if isinstance(a, (int, float)) else a != value(b))
                for a, b in zip(trimmed, wanted)
            ):
                raise ValueError(f"{NOTE12_NAME}: source and packed workbook differ.")
        ids = (r[1] for r in book["Fig2e cycles"].iter_rows(min_row=4, values_only=True))
        labels = list(ids)
        if not all(isinstance(s, str) for s in labels) or len(set(labels)) != len(labels):
            raise ValueError("Source track identifiers do not uniquely identify the rows.")
        print(f"Verified {len(book.sheetnames)} worksheets, all {len(MAIN + SUPP + EXTENDED_TABLES)} CSV-backed sheets, "
              f"the allocation table, the worksheet index, and {len(labels)} unique track labels.")
    finally:
        book.close()


if __name__ == "__main__":
    main()
