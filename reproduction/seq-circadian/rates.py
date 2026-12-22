"""Which signal rotates, and at what rate? (questions 2-4)

    python -I seq-circadian/rates.py

For every dataset and plane: per-collection mean direction and covariance axis, their
information per cell, the rate estimated from all collections by the mean direction and
by the covariance axis (matched weighted periodogram over DOMAIN), cell bootstrap
intervals (resampling cells within collections), the departure of the angles from
uniform rotation at the true rate, and the full-time-course profiles used in the figures.

Inference cells: the destructive part for the dynamic plane, half B for the split-sample
PCA plane, all cells for the label-free PCA plane. The centre of the mean direction is the
average of the pilot collection means (each collection weighted equally), which is the
centre of a uniformly rotating mean sampled evenly over whole cycles.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as cm  # noqa: E402

BOOT = 1000
DATASETS = [("SCN neuron", "scn-plane-neuron", cm.SCN_TIMES), ("SCN all", "scn-plane-all", cm.SCN_TIMES),
            ("fly LD", "fly-plane-LD", cm.FLY_TIMES), ("fly DD", "fly-plane-DD", cm.FLY_TIMES)]
PLANES = {"dynamic": ("dyn", "destructive"), "pca": ("pca", None), "pca-half": ("pcahalf", "B")}


def coordinates(stamp, plane):
    table = pd.read_csv(cm.DERIVED / f"{stamp}.csv.gz")
    column, subset = PLANES[plane]
    z = table[f"{column}_re"].to_numpy() + 1j * table[f"{column}_im"].to_numpy()
    if plane == "dynamic":
        pilot = (table["part"] == "pilot").to_numpy()
        use = ~pilot
    elif plane == "pca-half":
        pilot = (table["half"] == "A").to_numpy()   # centre from the half that fitted the plane
        use = ~pilot
    else:
        pilot = np.ones(len(table), bool)
        use = pilot
    return table, z, pilot, use


def centre_of(z, times_of_cells, times, mask):
    return np.mean([z[mask & (times_of_cells == t)].mean() for t in times])


def collection_moments(z, times_of_cells, times, centre):
    rows = []
    for t in times:
        zz = z[times_of_cells == t]
        m = cm.mean_stats(zz, centre)
        a = cm.axis_stats(zz)
        rows.append(dict(time=t, n=len(zz), mean_angle=np.degrees(np.angle(m["M"])), mean_radius=abs(m["M"]),
                         p_cell=m["p_cell"], axis_angle=np.degrees(np.angle(a["Z"])) / 2, rho=a["rho"],
                         q_cell=a["q_cell"], q_gauss=a["q_gauss"], M=m["M"], Z=a["Z"],
                         vperp_mean=m["vperp"], vperp_axis=a["vperp"]))
    return rows


def estimates(rows, times):
    M = np.array([r["M"] for r in rows])
    Z = np.array([r["Z"] for r in rows])
    n = np.array([r["n"] for r in rows], float)
    d = n * np.abs(M) / np.array([r["vperp_mean"] for r in rows])
    c = n * np.abs(Z) / np.array([r["vperp_axis"] for r in rows])
    return (cm.argmax_rate(M, d, times, 1), cm.argmax_rate(Z, c, times, 2))


def bootstrap(z, times_of_cells, times, centre, rng, reps=BOOT):
    groups = [z[times_of_cells == t] for t in times]
    out = np.empty((reps, 2))
    for b in range(reps):
        rows = []
        for t, zz in zip(times, groups):
            s = zz[rng.integers(len(zz), size=len(zz))]
            m = cm.mean_stats(s, centre)
            a = cm.axis_stats(s)
            rows.append(dict(n=len(s), M=m["M"], Z=a["Z"], vperp_mean=m["vperp"], vperp_axis=a["vperp"]))
        out[b] = estimates(rows, times)
    return out


def main():
    collection_rows, rate_rows, profile_rows = [], [], []
    for d_index, (label, stamp, times) in enumerate(DATASETS):
        for p_index, plane in enumerate(PLANES):
            table, z, pilot, use = coordinates(stamp, plane)
            tcell = table["time"].to_numpy()
            centre = centre_of(z, tcell, times, pilot)
            rows = collection_moments(z[use], tcell[use], times, centre)
            for r in rows:
                collection_rows.append(dict(dataset=label, plane=plane, **{k: (round(v, 6) if isinstance(v, float) else v)
                                                                            for k, v in r.items() if k not in ("M", "Z")}))
            est_mean, est_axis = estimates(rows, times)
            rng = np.random.default_rng(cm.seed(1, d_index, p_index))
            boot = bootstrap(z[use], tcell[use], times, centre, rng)
            tt = np.asarray(times, float)
            for name, est, col, harmonic, period, angle_key in (("mean", est_mean, 0, 1, 360.0, "mean_angle"),
                                                               ("axis", est_axis, 1, 2, 180.0, "axis_angle")):
                lo, hi = np.percentile(boot[:, col], [2.5, 97.5])
                angles = np.array([r[angle_key] for r in rows])
                # residuals from uniform rotation at the truth and at the estimate (phase profiled)
                res_truth = []
                # The SCN covariance axis makes one half-turn per circadian cycle (Fig. 8a).
                divisor = harmonic if label.startswith("SCN") else 1
                reference = cm.TRUTH / divisor
                band_lo, band_hi = (v / divisor for v in cm.TRUTH_BAND)
                for rate in (reference, est):
                    phases = harmonic * np.deg2rad(angles - rate * tt) if harmonic == 1 else np.deg2rad(2 * (angles - rate * tt))
                    centre_phase = np.angle(np.mean(np.exp(1j * phases)))
                    resid = np.angle(np.exp(1j * (phases - centre_phase)))
                    res_truth.append(np.degrees(resid) / harmonic)
                info = np.array([r["p_cell"] if name == "mean" else r["q_cell"] for r in rows])
                counts = np.array([r["n"] for r in rows], float)
                # sampling standard error of each collection angle (deg): direction 2/sqrt(n p), axis 1/sqrt(n q)
                se = np.degrees((2.0 if name == "mean" else 1.0) / np.sqrt(counts * info))
                dispersion_fit = float(np.sum((res_truth[1] / se) ** 2) / (len(times) - 2))
                rate_rows.append(dict(dataset=label, plane=plane, estimator=name, collections=len(times),
                                      cells=int(sum(r["n"] for r in rows)), estimate=round(est, 3),
                                      boot_low=round(lo, 3), boot_high=round(hi, 3),
                                      boot_sd=round(float(np.std(boot[:, col])), 3),
                                      truth_in_interval=bool(lo <= band_hi and hi >= band_lo),
                                      tolerance_at_truth=round(cm.required_tolerance(angles, tt, reference, period), 2),
                                      rms_residual_truth=round(float(np.sqrt(np.mean(res_truth[0] ** 2))), 2),
                                      max_residual_truth=round(float(np.max(np.abs(res_truth[0]))), 2),
                                      rms_residual_fit=round(float(np.sqrt(np.mean(res_truth[1] ** 2))), 2),
                                      dispersion_fit=round(dispersion_fit, 2),
                                      median_angle_se=round(float(np.median(se)), 2),
                                      info_per_cell_median=round(float(np.median(info)), 5),
                                      info_per_cell_min=round(float(np.min(info)), 5),
                                      info_per_cell_max=round(float(np.max(info)), 5)))
            # profiles over the wide grid for the figures
            M = np.array([r["M"] for r in rows])
            Z = np.array([r["Z"] for r in rows])
            n = np.array([r["n"] for r in rows], float)
            dw = n * np.abs(M) / np.array([r["vperp_mean"] for r in rows])
            cw = n * np.abs(Z) / np.array([r["vperp_axis"] for r in rows])
            grid = np.linspace(-90, 90, 721)
            pm = cm.profile(M, dw, times, 1, grid)
            pa = cm.profile(Z, cw, times, 2, grid)
            for g, a_, b_ in zip(grid, pm / pm.max(), pa / pa.max()):
                profile_rows.append(dict(dataset=label, plane=plane, rate=round(g, 3), mean_profile=round(a_, 5),
                                         axis_profile=round(b_, 5)))
            print(f"{label:10s} {plane:8s} mean {est_mean:7.2f} axis {est_axis:7.2f}", flush=True)
    cm.write_csv(cm.RESULTS / "collections.csv", collection_rows)
    cm.write_csv(cm.RESULTS / "rates.csv", rate_rows)
    cm.write_csv(cm.RESULTS / "profiles.csv", profile_rows)


if __name__ == "__main__":
    main()
