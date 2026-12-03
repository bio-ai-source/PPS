"""Calibration of pilot predictions, planned versus conventional schedules, key numbers.

    python -I seq-circadian/summarize.py

Reads results/design-replays.csv.gz (designs.py), rates.csv (rates.py), fly-*.csv (fly.py)
and planes.csv (plane.py); writes design-calibration.csv, design-named.csv and key-numbers.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as cm  # noqa: E402

EVENTS = ("kept", "excl far", "excl near", "excl all")
BOOT = 2000


def calibration(d):
    rows = []
    rng = np.random.default_rng(cm.seed(4))
    for (signal, tolerance), s in d[d.K >= 3].groupby(["signal", "tolerance"]):
        for event in EVENTS:
            x = s[f"predicted {event}"].to_numpy()
            y = s[f"observed {event}"].to_numpy()
            slope = np.polyfit(x, y, 1)[0] if x.std() > 1e-9 else np.nan
            boots = []
            for _ in range(BOOT):
                i = rng.integers(len(x), size=len(x))
                if x[i].std() > 1e-9:
                    boots.append(np.polyfit(x[i], y[i], 1)[0])
            lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))
            rows.append(dict(signal=signal, tolerance=tolerance, event=event, rows=len(s),
                             predicted_mean=round(x.mean(), 4), observed_mean=round(y.mean(), 4),
                             mae=round(np.abs(x - y).mean(), 4), slope=round(slope, 3), slope_low=round(lo, 3),
                             slope_high=round(hi, 3), spearman=round(pd.Series(x).corr(pd.Series(y), method="spearman"), 3)))
    return pd.DataFrame(rows)


def equal_class(schedule):
    t = [int(v) for v in schedule.split("-")]
    g = np.diff(t)
    return f"equal {g[0]} h" if len(set(g)) == 1 else None


def named(d):
    rows = []
    d = d.copy()
    d["class"] = d["schedule"].map(equal_class)
    for (signal, tolerance, n), s in d.groupby(["signal", "tolerance", "n"]):
        for K in (2, 3, 4):
            sk = s[s.K == K]
            if sk.empty:
                continue
            for event in ("excl far", "excl all"):
                planned = sk.sort_values([f"predicted {event}", "psi_min_per_cell"], ascending=False).iloc[0]
                rows.append(dict(signal=signal, tolerance=tolerance, n=n, K=K, event=event, design="planned (pilot)",
                                 schedule=planned.schedule, members=1, predicted=planned[f"predicted {event}"],
                                 observed=planned[f"observed {event}"], observed_kept=planned["observed kept"],
                                 observed_min=planned[f"observed {event}"], observed_max=planned[f"observed {event}"]))
                maxmin = sk.sort_values("psi_min_per_cell", ascending=False).iloc[0]
                rows.append(dict(signal=signal, tolerance=tolerance, n=n, K=K, event=event, design="max-min separation",
                                 schedule=maxmin.schedule, members=1, predicted=maxmin[f"predicted {event}"],
                                 observed=maxmin[f"observed {event}"], observed_kept=maxmin["observed kept"],
                                 observed_min=maxmin[f"observed {event}"], observed_max=maxmin[f"observed {event}"]))
                rows.append(dict(signal=signal, tolerance=tolerance, n=n, K=K, event=event, design="all schedules (median)",
                                 schedule="", members=len(sk), predicted=sk[f"predicted {event}"].median(),
                                 observed=sk[f"observed {event}"].median(), observed_kept=sk["observed kept"].median(),
                                 observed_min=sk[f"observed {event}"].min(), observed_max=sk[f"observed {event}"].max()))
                for cls, sc in sk.groupby("class"):
                    rows.append(dict(signal=signal, tolerance=tolerance, n=n, K=K, event=event, design=cls,
                                     schedule=";".join(sc.schedule), members=len(sc),
                                     predicted=sc[f"predicted {event}"].mean(), observed=sc[f"observed {event}"].mean(),
                                     observed_kept=sc["observed kept"].mean(), observed_min=sc[f"observed {event}"].min(),
                                     observed_max=sc[f"observed {event}"].max()))
    out = pd.DataFrame(rows)
    for c in ("predicted", "observed", "observed_kept", "observed_min", "observed_max"):
        out[c] = out[c].astype(float).round(4)
    return out


def main():
    d = pd.read_csv(cm.RESULTS / "design-replays.csv.gz")
    cal = calibration(d)
    cal.to_csv(cm.RESULTS / "design-calibration.csv", index=False)
    nm = named(d)
    nm.to_csv(cm.RESULTS / "design-named.csv", index=False)
    rates = pd.read_csv(cm.RESULTS / "rates.csv")
    planes = pd.read_csv(cm.RESULTS / "planes.csv")
    disp = pd.read_csv(cm.RESULTS / "fly-plate-dispersion.csv")
    single = pd.read_csv(cm.RESULTS / "fly-single-plate.csv")
    pilot = pd.read_csv(cm.RESULTS / "design-pilot.csv")
    lines = ["# Key numbers (seq-circadian)", ""]
    lines.append("## Planes")
    for r in planes.itertuples():
        lines.append(f"- {r.dataset} {r.plane}: cells {r.cells}; eigenvalues {r.eig1:.3f}/{r.eig2:.3f}/{r.eig3:.3f}; "
                     f"explained {r.explained1:.3f}+{r.explained2:.3f}; handedness {r.handedness:.3f}")
    lines += ["", "## Rates from all collections (deg/h; cell bootstrap 95% interval)"]
    for r in rates.itertuples():
        lines.append(f"- {r.dataset} {r.plane} {r.estimator}: {r.estimate:.2f} [{r.boot_low:.2f}, {r.boot_high:.2f}] "
                     f"(cells {r.cells}); RMS departure from the true line {r.rms_residual_truth:.1f} deg, from the fitted "
                     f"line {r.rms_residual_fit:.1f} deg (median sampling SE {r.median_angle_se:.1f} deg, dispersion "
                     f"{r.dispersion_fit:.1f}); information per cell median {r.info_per_cell_median:.3f}")
    lines += ["", f"Pilot rates (SCN neurons, dynamic plane): " + ", ".join(f"{r.signal} {r.pilot_rate:.2f}" for r in pilot.itertuples())]
    lines += ["", "## Calibration of pilot predictions (3- and 4-collection schedules, n in 25-400)"]
    for r in cal.itertuples():
        lines.append(f"- {r.signal} / tolerance {r.tolerance} / {r.event}: predicted {r.predicted_mean:.3f}, observed "
                     f"{r.observed_mean:.3f}, MAE {r.mae:.3f}, slope {r.slope:.2f} [{r.slope_low:.2f}, {r.slope_high:.2f}], "
                     f"Spearman {r.spearman:.2f} ({r.rows} rows)")
    lines += ["", "## Planned and conventional schedules (mean direction, declared tolerance)"]
    sel = nm[(nm.signal == "mean") & (nm.tolerance == "declared")]
    for r in sel.itertuples():
        lines.append(f"- n={r.n} K={r.K} {r.event} | {r.design} {r.schedule[:60]}: predicted {r.predicted:.3f}, observed "
                     f"{r.observed:.3f} (range {r.observed_min:.3f}-{r.observed_max:.3f}), kept {r.observed_kept:.3f}")
    lines += ["", "## Fly plates: dispersion of plate statistics within a time of day (1 = sampling noise only)"]
    for r in disp[disp.time == "all"].itertuples():
        lines.append(f"- {r.condition} {r.plane} {r.signal}: D/df = {r.dispersion:.2f} (df {r.df})")
    lines += ["", "## Fly single-plate experiments (one plate per time of day)"]
    for r in single.itertuples():
        lines.append(f"- {r.condition} {r.plane} {r.signal}: median {r.median:.2f} [{r.q025:.2f}, {r.q975:.2f}], "
                     f"median |error| {r.median_abs_error_vs_15:.2f}, within 3 deg/h {r.within_3:.3f}")
    (cm.RESULTS / "key-numbers.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:4]))
    print(cal.to_string(index=False))


if __name__ == "__main__":
    main()
