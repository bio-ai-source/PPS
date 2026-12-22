"""Per-sample offsets in replicate plates, and single-plate experiments (questions 3 and 6).

    python -I seq-circadian/fly.py

Drosophila clock neurons were sequenced on 6 (LD) or 8 (DD) plates per time of day, from
two or three collection dates. Plates collected at the same time differ only by
sample-level effects and sampling noise, so they measure per-collection offsets directly.

1. Dispersion of plate statistics within a time of day, relative to sampling noise:
     mean   D = sum_p n_p (m_p - m)' V^-1 (m_p - m),   V = pooled within-plate covariance of cells;
     axis   the same for the centred second moment, each cell centred at its own plate mean
            (an offset of a whole plate leaves it unchanged).
   D / (2 (P - 1)) is about 1 without plate effects (chi-square with 2 (P - 1) degrees of freedom).
   The same statistic for the SCN (one sample per time) is computed from the scatter of the
   collection angles about uniform rotation in rates.py.
2. Single-plate experiments: one plate per time of day (6 collections), drawn 2,000 times at
   random; the rate from the mean direction (centre = average of the six plate means) and its
   error against the truth.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import chi2  # noqa: E402

import common as cm  # noqa: E402

DRAWS = 2000
MIN_CELLS = 10


def per_cell(z, plates, signal):
    """Per-cell contributions (complex) for a signal; the axis centres every cell at its plate mean."""
    if signal == "mean":
        return z.copy()
    out = np.empty_like(z)
    for p in np.unique(plates):
        sel = plates == p
        c = z[sel] - z[sel].mean()
        out[sel] = c ** 2
    return out


def dispersion(values, plates):
    labels = [p for p in np.unique(plates) if np.sum(plates == p) >= MIN_CELLS]
    means = np.array([values[plates == p].mean() for p in labels])
    counts = np.array([np.sum(plates == p) for p in labels], float)
    resid = np.concatenate([values[plates == p] - values[plates == p].mean() for p in labels])
    V = np.cov(np.stack([resid.real, resid.imag]), bias=False)
    grand = np.sum(counts * means) / counts.sum()
    d = means - grand
    x = np.stack([d.real, d.imag], -1)
    D = float(np.sum(counts * np.einsum("pi,ij,pj->p", x, np.linalg.inv(V), x)))
    df = 2 * (len(labels) - 1)
    return D, df, len(labels)


def main():
    rows, single = [], []
    for c_index, condition in enumerate(("LD", "DD")):
        table = pd.read_csv(cm.DERIVED / f"fly-plane-{condition}.csv.gz", dtype={"group": str})
        cells = cm.load_fly(condition)
        plates_all = cells["plate"].to_numpy()
        for plane, column in (("dynamic", "dyn"), ("pca", "pca")):
            z = table[f"{column}_re"].to_numpy() + 1j * table[f"{column}_im"].to_numpy()
            tcell = table["time"].to_numpy()
            for signal in ("mean", "axis"):
                total_D, total_df = 0.0, 0
                for t in cm.FLY_TIMES:
                    sel = tcell == t
                    values = per_cell(z[sel], plates_all[sel], signal)
                    D, df, P = dispersion(values, plates_all[sel])
                    total_D += D
                    total_df += df
                    rows.append(dict(condition=condition, plane=plane, signal=signal, time=t, plates=P, D=round(D, 2), df=df,
                                     dispersion=round(D / df, 3), p_value=float(chi2.sf(D, df))))
                rows.append(dict(condition=condition, plane=plane, signal=signal, time="all", plates=np.nan,
                                 D=round(total_D, 2), df=total_df, dispersion=round(total_D / total_df, 3),
                                 p_value=float(chi2.sf(total_D, total_df))))
            # single-plate experiments
            rng = np.random.default_rng(cm.seed(3, c_index, 0 if plane == "dynamic" else 1))
            by_time = {t: [p for p in np.unique(plates_all[tcell == t]) if np.sum((tcell == t) & (plates_all == p)) >= MIN_CELLS]
                       for t in cm.FLY_TIMES}
            estimates = {"mean": [], "axis": []}
            for _ in range(DRAWS):
                chosen = [rng.choice(by_time[t]) for t in cm.FLY_TIMES]
                groups = [z[(tcell == t) & (plates_all == p)] for t, p in zip(cm.FLY_TIMES, chosen)]
                centre = np.mean([g.mean() for g in groups])
                ms = [cm.mean_stats(g, centre) for g in groups]
                axs = [cm.axis_stats(g) for g in groups]
                M = np.array([m["M"] for m in ms])
                Z = np.array([a["Z"] for a in axs])
                nn = np.array([len(g) for g in groups], float)
                estimates["mean"].append(cm.argmax_rate(M, nn * np.abs(M) / np.array([m["vperp"] for m in ms]), cm.FLY_TIMES, 1))
                estimates["axis"].append(cm.argmax_rate(Z, nn * np.abs(Z) / np.array([a["vperp"] for a in axs]), cm.FLY_TIMES, 2))
            for signal, values in estimates.items():
                v = np.asarray(values)
                err = v - cm.TRUTH
                single.append(dict(condition=condition, plane=plane, signal=signal, draws=DRAWS,
                                   median=round(float(np.median(v)), 3), q025=round(float(np.percentile(v, 2.5)), 3),
                                   q975=round(float(np.percentile(v, 97.5)), 3),
                                   median_abs_error_vs_15=round(float(np.median(np.abs(err))), 3),
                                   within_3=round(float(np.mean(np.abs(err) <= 3)), 4)))
            print(f"{condition} {plane} done", flush=True)
    cm.write_csv(cm.RESULTS / "fly-plate-dispersion.csv", rows)
    cm.write_csv(cm.RESULTS / "fly-single-plate.csv", single)


if __name__ == "__main__":
    main()
