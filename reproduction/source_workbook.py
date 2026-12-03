"""Check Source-Data.xlsx against its CSVs or refresh the supplementary analysis sheets."""

import argparse
import csv
from math import isclose
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from pps import exclusion_cap


PAPER = Path(__file__).resolve().parent
WORKBOOK = PAPER / "Source-Data.xlsx"
EXTRA_SHEETS = {
    "Figure 1": ("Values plotted in Fig. 1c-f: visit information, separation curves and summary results",
                 "source-data/figure-1-overview.csv"),
    "Figure 4ab": ("Gaussian visit timing and angular tolerance in Fig. 4a and b", "resolution-theory/mechanism-curves.csv"),
    "Single visit moves": ("Equal-spacing alias and least separated remote rival", "resolution-theory/benchmark-alias.csv"),
    "Small timing changes": ("Local rival-rate refits under small changes of one visit", "resolution-theory/small-displacements.csv"),
    "Branch exponents": ("Known-spectrum optimal binary exponents at a fixed gap of pi", "resolution-theory/branch-exponents.csv"),
    "Tolerance and KL": ("Fraction of Gaussian KL retained at the shifted three-visit times", "resolution-theory/tolerance-separation.csv"),
    "RPE1 candidate radii": ("Minimum angular tolerance admitting each named candidate on the empirical axes", "source-data/rpe1-candidate-margins.csv"),
    "RPE1 margin resamples": ("Whole-track resampling of the empirical three-candidate angular margin", "source-data/rpe1-margin-bootstrap.csv"),
    "RPE1 archive transfer": ("Cross-archive transfer of the fixed RPE1 reference slopes", "rpe1-transfer/results/schedule-transfer.csv"),
    "RPE1 transfer fits": ("Dense fits by RPE1 filename group and time origin", "rpe1-transfer/results/dense-fits.csv"),
    "Oracle counts": ("Simple-law power and counts per visit for two schedules", "rival-power/oracle-counts.csv"),
    "Elliptical directions": ("Bounds on direction-only KL in known-center elliptical models", "angular-directions/angular-kl.csv"),
    "Figure 5": ("RPE1 model fit and exclusion by window, reference half and tolerance",
                 "source-data/figure-5-series.csv"),
    "U2OS phase composition": ("Within-phase and between-phase covariance contributions in U2OS",
                               "external-check/results/phase-decomposition.csv"),
    "U2OS reference": ("U2OS slope, eigengap, residual and leave-one-out checks",
                       "external-check/results/summary.csv"),
    "U2OS dense axes": ("U2OS framewise covariance axes",
                        "external-check/results/dense.csv"),
    "U2OS split": ("U2OS track assignments to the two disjoint subsets",
                   "external-check/results/split.csv"),
    "RPE1 windows": ("RPE1 replay across all common six-hour windows",
                     "rpe1-windows/results/window-replay.csv"),
    "RPE1 window fits": ("Linear and quadratic fits by window and reference half",
                         "rpe1-windows/results/dense-fits.csv"),
    "Axis tolerance": ("Joint counts by angular tolerance, schedule and origin",
                       "model-tolerance/tolerance-replay.csv"),
    "Gaussian power": ("Upper bound on exclusion for a specified simple Gaussian rival",
                       "rival-power/gaussian-power.csv"),
    "Damping designs": ("Schedules selected under different planning damping constants",
                        "design-sensitivity/results/selected-schedules.csv"),
    "Damping errors": ("Large errors and squared errors under planning and fitting choices",
                       "design-sensitivity/results/performance.csv"),
    "Damping contrasts": ("Within-draw comparisons across damping choices",
                          "design-sensitivity/results/paired-contrasts.csv"),
    "Damping grid": ("Certified objective margins for the design search",
                     "design-sensitivity/results/design-grid-check.csv"),
}
# Sheets that keep a fixed position among the figure sheets; the others are appended.
POSITIONS = {"Figure 1": 0, "Figure 4ab": 4, "Figure 5": 5}


def parse_value(value):
    if value in (None, ""):
        return None
    if value in ("inf", "-inf"):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            try:
                return float(value)
            except ValueError:
                pass
    return value


def compare_rows(expected, observed, location):
    if len(observed) < len(expected) or any(v is not None for v in observed[len(expected):]):
        raise ValueError(f"Column count differs in {location}")
    for j, (value, actual) in enumerate(zip(expected, observed), start=1):
        value, actual = parse_value(value), parse_value(actual)
        if value == actual:
            continue
        if isinstance(value, float) and isinstance(actual, (int, float)):
            if isclose(value, actual, abs_tol=1e-13, rel_tol=5e-13):
                continue
        raise ValueError(f"{location} column {j}: CSV {value!r}, workbook {actual!r}")


def check_workbook(path):
    book = load_workbook(path, read_only=True, data_only=True)
    if "Index" in book and "Fig2e cycles" in book:
        book.close()
        from source_data import check
        return check(path)
    tables = {}
    for sheet in book:
        rows = list(sheet.values)
        for i, row in enumerate(rows):
            if not row or not isinstance(row[0], str):
                continue
            reference = row[0].partition("    /    ")[0]
            if not reference.endswith(".csv"):
                continue
            file = PAPER / reference
            with file.open(encoding="utf-8", newline="") as stream:
                csv_rows = list(csv.reader(stream))
            id_column = next((csv_rows[0].index(h) for h in ("filename_prefix", "group")
                              if h in csv_rows[0]), None)
            for n, csv_row in enumerate(csv_rows, start=i + 1):
                compare_rows(csv_row, rows[n], f"{sheet.title} row {n + 1}")
                if id_column is not None and csv_row[id_column] != rows[n][id_column]:
                    raise ValueError(f"Filename prefix differs in {sheet.title} row {n + 1}")
            if i + 1 + len(csv_rows) < len(rows) and any(x is not None for x in rows[i + 1 + len(csv_rows)]):
                raise ValueError(f"Unexpected trailing data for {file.name} in {sheet.title}")
            tables[reference] = len(csv_rows) - 1
    figure3 = list(book["Figure 3"].values)
    grid = np.logspace(-2.4, 2.6, 400)
    for n, (kl, cap) in enumerate(zip(grid, exclusion_cap(2 * grid, .05)), start=701):
        compare_rows([kl, cap], figure3[n], f"Figure 3 row {n + 1}")
    for n, line in enumerate([["a", "identity", 0, 0, 1, 1],
                              ["c", "identity", .001, .001, 40, 40],
                              ["c", "ten times bound", .001, .01, 40, 400]], start=1106):
        compare_rows(line, figure3[n], f"Figure 3 row {n + 1}")
    expected = set(p.relative_to(PAPER).as_posix() for pattern in [
        "source-data/*.csv", "source-data/rpe1/*.csv", "estimator-benchmark/results/*.csv",
        "schedule-benchmark/results/*.csv",
    ] for p in PAPER.glob(pattern))
    expected.update(reference for _, reference in EXTRA_SHEETS.values())
    if missing := expected - tables.keys():
        raise ValueError(f"CSV sources missing from workbook: {sorted(missing)}")
    expected_figure5 = figure5_series()
    if expected_figure5:
        with (PAPER / "source-data/figure-5-series.csv").open(encoding="utf-8", newline="") as stream:
            actual_rows = list(csv.reader(stream))
        for i, (expected_row, actual_row) in enumerate(zip(expected_figure5, actual_rows, strict=True)):
            compare_rows(expected_row, actual_row, f"Figure 5 series row {i + 1}")
    book.close()
    print(f"{len(tables)} CSV tables, {sum(tables.values())} data rows, and 403 analytic plot rows verified.")


def figure5_series():
    def rows(path):
        with (PAPER / path).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    inputs = ("source-data/rpe1/dense-reference.csv", "rpe1-windows/results/window-replay.csv",
              "model-tolerance/tolerance-replay.csv")
    series = [["panel", "reference_half", "start_frame", "x_units", "x", "series", "y_units", "y"]]
    for r in rows(inputs[0]):
        origin, time = int(r["start_frame"]), float(r["hours"])
        if origin == 0:
            for field in ("reference_angle_deg", "fitted_angle_deg", "reference_angle_lower_deg",
                          "reference_angle_upper_deg"):
                series.append(["a", "A", origin, "hours", time, field, "degrees", float(r[field])])
        residual = float(r["reference_angle_deg"]) - float(r["fitted_angle_deg"])
        series.append(["b", "A", origin, "hours", time, "residual", "degrees", residual])
    for r in rows(inputs[1]):
        if r["schedule"] == "shifted":
            for field in ("keep_exclude_plus", "keep_exclude_both"):
                percent = 100 * int(r[field]) / int(r["trials"])
                series.append(["c", r["reference_half"], int(r["start_frame"]), "minutes",
                               int(r["start_minutes"]), field, "percent", percent])
    for r in rows(inputs[2]):
        if r["origin_frame"] == "6" and r["schedule"] == "shifted":
            for field in ("reference_kept", "reference_kept_positive_alias_excluded",
                          "reference_kept_both_aliases_excluded"):
                percent = 100 * int(r[field]) / int(r["trials"])
                series.append(["d", "A", 6, "degrees", float(r["tolerance_deg"]), field, "percent", percent])
    return series


def refresh_workbook(template, destination):
    with template.open("rb") as source:
        layout = load_workbook(source, read_only=True)
        is_current = "Index" in layout and "Fig2e cycles" in layout
        layout.close()
    if is_current:
        from source_data import main as build
        build(destination)
        return
    series = figure5_series()
    if series:
        with (PAPER / "source-data" / "figure-5-series.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerows(series)
    book = load_workbook(template)
    for sheet_name, (title, reference) in EXTRA_SHEETS.items():
        path = PAPER / reference
        if sheet_name in book:
            del book[sheet_name]
        with path.open(encoding="utf-8", newline="") as stream:
            headers, *data = csv.reader(stream)
        sheet = book.create_sheet(sheet_name, index=POSITIONS.get(sheet_name))
        sheet.append([title])
        sheet.append([reference])
        sheet.append(headers)
        for row in data:
            sheet.append([v if h in ("filename_prefix", "group") else parse_value(v)
                          for h, v in zip(headers, row, strict=True)])
        sheet.freeze_panes = "B4"
        sheet.auto_filter.ref = f"A3:{get_column_letter(len(headers))}{sheet.max_row}"
        sheet.sheet_view.showGridLines = False
        for cell in sheet[1]:
            cell.fill = PatternFill("solid", fgColor="19445A")
            cell.font = Font(color="FFFFFF", bold=True, size=13)
        sheet.row_dimensions[1].height = 24
        sheet["A2"].font = Font(size=9, color="526875", italic=True)
        for j, h in enumerate(headers, start=1):
            col = get_column_letter(j)
            cell = sheet.cell(3, j)
            cell.fill = PatternFill("solid", fgColor="E1EFF1")
            cell.font = Font(bold=True, color="214752", size=10)
            cell.alignment = Alignment(vertical="center")
            width = max(len(h) + 3, max((len(str(row[j-1])) for row in data), default=0) + 1)
            sheet.column_dimensions[col].width = min(55, max(11, width))
        sheet.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(headers))
        sheet.merge_cells(start_row=2, start_column=1, end_row=2, end_column=len(headers))
    temporary = destination.with_name(f"{destination.stem}.tmp.xlsx")
    book.save(temporary)
    book.close()
    try:
        check_workbook(temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=WORKBOOK)
    parser.add_argument("--refresh", type=Path, metavar="OUTPUT",
                        help="Refresh supplementary sheets from available CSVs and validate before saving")
    options = parser.parse_args()
    if options.refresh:
        refresh_workbook(options.workbook, options.refresh)
    else:
        check_workbook(options.workbook)
