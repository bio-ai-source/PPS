"""Write the booktabs tables of si-note.tex from the result CSVs.

    python make_tables.py      # writes tables/*.tex
"""
from pathlib import Path

import numpy as np

import common as cm

TABLES = cm.HERE / "tables"


def p(x, digits=1):
    return f"{100 * float(x):.{digits}f}"


def write(name, body):
    TABLES.mkdir(exist_ok=True)
    (TABLES / f"{name}.tex").write_text(body, encoding="utf-8")


def table_destructive():
    s = cm.read_csv(cm.RESULTS / "destructive-summary.csv")
    def get(pop, n, protocol, schedule, origin="6"):
        return next(r for r in s if r["population"] == pop and r["n"] == str(n) and r["protocol"] == protocol
                    and r["schedule"] == schedule and r["origin"] == origin)
    lines = [r"\begin{tabular}{lrrrrrrrr}\toprule",
             r" & & & \multicolumn{2}{c}{Reference kept} & \multicolumn{2}{c}{Kept, $+60$ excluded} & \multicolumn{2}{c}{Kept, both excluded}\\",
             r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
             r"Population & $n$ & Reference slope & Destr. & Repl. & Destr. & Repl. & Destr. & Repl.\\\midrule"]
    pops = [(a, 50) for a in cm.ACQUISITIONS] + [("pooled", 100)]
    for pop, n in pops:
        d, r = get(pop, n, "destructive", "shifted"), get(pop, n, "replacement", "shifted")
        label = {"pooled": "Pooled training", "0303": "0303 (control)"}.get(pop, pop)
        lines.append(f"{label} & {n} & ${float(d['gold_slope_deg_h']):.2f}$ & {p(d['kept_rate'])} & {p(r['kept_rate'])} & "
                     f"{p(d['kept_excl_up_rate'])} & {p(r['kept_excl_up_rate'])} & {p(d['kept_excl_both_rate'])} & "
                     f"{p(r['kept_excl_both_rate'])}\\\\")
    lines.append(r"\bottomrule\end{tabular}")
    write("destructive", "\n".join(lines) + "\n")


def table_prospective():
    rows = cm.read_csv(cm.RESULTS / "prospective-predictions.csv")
    order = ("equal", "shifted", "window-early", "window-late", "planned")
    lines = [r"\begin{tabular}{lrrrrrrrrr}\toprule",
             r" & \multicolumn{3}{c}{Pilot-planned visit} & \multicolumn{5}{c}{Observed: kept, both excluded (\%)} & Predicted\\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-9}",
             r"Acquisition & Middle (h) & $\eta_P$ & $\Lambda/4$ & Equal & Shifted & Win.\ early & Win.\ late & Planned & planned (\%)\\\midrule"]
    for origin in ("6", "0"):
        lines.append(rf"\multicolumn{{10}}{{l}}{{\emph{{Window starting {'30' if origin == '6' else '0'} min after mitosis}}}}\\")
        for a in cm.ACQUISITIONS:
            sel = {r["schedule"]: r for r in rows if r["acquisition"] == a and r["origin"] == origin and r["n"] == "50"}
            pl = sel["planned"]
            obs = " & ".join(p(sel[s]["obs_kept_excl_both_rate"]) for s in order)
            lines.append(f"{a} & {int(pl['middle_frame']) / 12:.2f} & {float(pl['pilot_tolerance_deg']):.1f} & "
                         f"{float(pl['overlap_threshold_deg']):.2f} & {obs} & {p(pl['pred_kept_excl_both'], 0)} "
                         f"[{p(pl['pred_kept_excl_both_p05'], 0)}, {p(pl['pred_kept_excl_both_p95'], 0)}]\\\\")
    lines.append(r"\bottomrule\end{tabular}")
    write("prospective", "\n".join(lines) + "\n")


def table_contrasts():
    rows = cm.read_csv(cm.RESULTS / "prospective-schedule-contrasts.csv")
    lines = [r"\begin{tabular}{llrrrr}\toprule",
             r"Origin & Planned minus & Median (points) & Range (points) & Planned better & Sign test $P$\\\midrule"]
    for r in rows:
        if r["event"] != "kept_excl_both":
            continue
        lines.append(f"{'30' if r['origin'] == '6' else '0'} min & {r['planned_minus']} & "
                     f"${100 * float(r['median_difference']):+.1f}$ & "
                     f"$[{100 * float(r['min_difference']):+.1f}, {100 * float(r['max_difference']):+.1f}]$ & "
                     f"{r['planned_better']}/9 & {float(r['sign_test_p']):.3f}\\\\")
    lines.append(r"\bottomrule\end{tabular}")
    write("contrasts", "\n".join(lines) + "\n")


def table_calibration():
    rows = cm.read_csv(cm.RESULTS / "prospective-calibration.csv")
    names = {"kept": "Reference kept", "kept_excl_up": "Kept, $+60$ excluded", "kept_excl_lo": "Kept, $-60$ excluded",
             "kept_excl_both": "Kept, both excluded"}
    lines = [r"\begin{tabular}{llrrrr}\toprule",
             r"Event & Predictor & Slope [95\% CI] & Intercept & MAE (points) & In 90\% PI\\\midrule"]
    for subset, title in (("n=50, schedules other than equal", "50 cells per visit, 72 combinations"),
                          ("n=100", "100 cells per visit, 30 combinations")):
        lines.append(rf"\multicolumn{{6}}{{l}}{{\emph{{{title}}}}}\\")
        for r in rows:
            if r["subset"] != subset:
                continue
            lines.append(f"{names[r['event']]} & {r['predictor']} & {float(r['calibration_slope']):.2f} "
                         f"[{float(r['slope_low']):.2f}, {float(r['slope_high']):.2f}] & "
                         f"${float(r['calibration_intercept']):+.2f}$ & {100 * float(r['mean_abs_error']):.1f} & "
                         f"{p(r['within_predictive_interval'], 0)}\\%\\\\")
    lines.append(r"\bottomrule\end{tabular}")
    write("calibration", "\n".join(lines) + "\n")


def table_sync():
    rows = cm.read_csv(cm.RESULTS / "sync-error-summary.csv")
    lines = [r"\begin{tabular}{rrrrrrrrrr}\toprule",
             r" & & & & \multicolumn{2}{c}{Shifted} & \multicolumn{4}{c}{Pilot planned}\\",
             r"\cmidrule(lr){5-6}\cmidrule(lr){7-10}",
             r"Window (min) & Curvature & Gap visit 3 & Slope & Kept & $+60$ excl. & Middle (h) & Kept & Both excl. & Predicted both\\\midrule"]
    for origin in ("6", "0"):
        lines.append(rf"\multicolumn{{10}}{{l}}{{\emph{{Origin {'30' if origin == '6' else '0'} min}}}}\\")
        for w in ("0", "30", "60", "120"):
            sh = next(r for r in rows if r["origin"] == origin and r["jitter_min"] == w and r["schedule"] == "shifted")
            pl = next(r for r in rows if r["origin"] == origin and r["jitter_min"] == w and r["schedule"] == "planned")
            lines.append(f"{w} & {float(sh['gold_curvature_deg']):.1f} & {float(sh['gold_gap_v3']):.2f} & "
                         f"${float(sh['gold_slope_deg_h']):.2f}$ & {p(sh['obs_kept_rate'])} & {p(sh['obs_kept_excl_up_rate'])} & "
                         f"{int(pl['middle_frame']) / 12:.2f} & {p(pl['obs_kept_rate'])} & {p(pl['obs_kept_excl_both_rate'])} & "
                         f"{p(pl['pred_kept_excl_both'])}\\\\")
    lines.append(r"\bottomrule\end{tabular}")
    write("sync", "\n".join(lines) + "\n")


def table_calibrated_sets():
    rows = cm.read_csv(cm.RESULTS / "calibrated-summary.csv")
    def one(test, schedule, arcs, data, tol, origin="6"):
        sel = [r for r in rows if test(r) and r["origin"] == origin and r["schedule"] == schedule and r["arcs"] == arcs
               and r["data"] == data and r["tolerance"] == tol]
        k = np.array([float(r["kept_rate"]) for r in sel])
        b = np.array([float(r["kept_excl_both_rate"]) for r in sel])
        if len(sel) == 1:
            return f"{100 * k[0]:.1f} / {100 * b[0]:.1f}"
        return f"{100 * np.median(k):.1f} / {100 * np.median(b):.1f}"
    groups = (("Split halves, $n=100$, with replacement", lambda r: r["setting"] == "split halves" and r["protocol"] == "replacement-n100", "shifted"),
              ("Split halves, $n=50$, destructive", lambda r: r["setting"] == "split halves" and r["protocol"] == "destructive", "shifted"),
              ("Pooled, $n=100$, shifted", lambda r: r["population"] == "pooled", "shifted"),
              ("Pooled, $n=100$, planned", lambda r: r["population"] == "pooled", "planned"),
              ("9 acquisitions (median), shifted", lambda r: r["population"] in cm.ACQUISITIONS, "shifted"),
              ("9 acquisitions (median), planned", lambda r: r["population"] in cm.ACQUISITIONS, "planned"))
    lines = [r"\begin{tabular}{lllll}\toprule",
             r" & \multicolumn{2}{c}{Observed clouds} & \multicolumn{2}{c}{Aligned diagnostic}\\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"Setting (origin 30 min) & Wald & Bootstrap & Wald & Bootstrap\\\midrule"]
    for label, test, schedule in groups:
        for tol, tname in (("none", "no tolerance"), ("declared", "pilot tolerance")):
            cells = [one(test, schedule, a, d, tol) for d in ("observed", "aligned") for a in ("wald", "bootstrap")]
            cells = [cells[0], cells[1], cells[2], cells[3]]
            lines.append(f"{label}, {tname} & " + " & ".join(cells) + r"\\")
    lines.append(r"\bottomrule\end{tabular}")
    write("calibrated-sets", "\n".join(lines) + "\n")


if __name__ == "__main__":
    table_destructive()
    table_prospective()
    table_contrasts()
    table_calibration()
    table_sync()
    table_calibrated_sets()
    print("Tables written to", TABLES)
