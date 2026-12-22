"""Independent checks of the seq-circadian results (offline: derived/ and results/ only).

    python -I seq-circadian/check_circadian.py      # about 1 minute

1. The stored coordinates of SCN neurons are reproduced by refitting both planes from
   derived/scn-cells.csv.gz.
2. Rates from all collections (SCN neurons, every plane) are recomputed and match rates.csv.
3. A subset of destructive replays and pilot predictions is rerun from the same seeds and
   matches design-replays.csv.gz exactly.
4. Exact aliasing: for every pair of collections 24 h apart the mean-direction set accepts
   15 deg/h if and only if it accepts 0 deg/h, in every replay.
5. Fly plate dispersions are recomputed for one condition and match.
6. The SCN mean estimate and bootstrap limits match the deposited table.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as cm  # noqa: E402
import designs  # noqa: E402
import fly  # noqa: E402
import plane as planes  # noqa: E402
import rates  # noqa: E402

failures = []


def check(condition, message):
    print(("ok   " if condition else "FAIL ") + message)
    if not condition:
        failures.append(message)


def coordinates():
    table = cm.load_scn("neuron")
    stored = pd.read_csv(cm.DERIVED / "scn-plane-neuron.csv.gz")
    X, depth = cm.log_expression(table, cm.CLOCK_MOUSE)
    plane = cm.Plane(X, depth, cm.CLOCK_MOUSE, cm.CANONICAL_MOUSE)
    z = plane.project(X, depth)
    check(np.allclose(z.real, stored.pca_re, atol=2e-6) and np.allclose(z.imag, stored.pca_im, atol=2e-6),
          "label-free PCA coordinates reproduced")
    pilot = (stored.part == "pilot").to_numpy()
    standardize = planes.Standardizer(X[pilot], depth[pilot])
    S = standardize(X, depth)
    loadings, score, _ = planes.dynamic_plane(S[pilot], table["ct"].to_numpy()[pilot], cm.CLOCK_MOUSE, cm.CANONICAL_MOUSE)
    z = S @ loadings
    check(np.allclose(z.real, stored.dyn_re, atol=2e-6) and np.allclose(z.imag, stored.dyn_im, atol=2e-6),
          "dynamic-plane coordinates reproduced from the pilot alone")
    keys = (table["sample"].astype(str) + ":" + table["barcode"].astype(str)).tolist()
    check(np.array_equal(cm.hashed_fraction(keys) < 0.2, pilot), "pilot assignment reproduced from hashed identifiers")


def rate_estimates():
    stored = pd.read_csv(cm.RESULTS / "rates.csv")
    for plane in rates.PLANES:
        table, z, pilot, use = rates.coordinates("scn-plane-neuron", plane)
        t = table["time"].to_numpy()
        centre = rates.centre_of(z, t, cm.SCN_TIMES, pilot)
        rows = rates.collection_moments(z[use], t[use], cm.SCN_TIMES, centre)
        est_mean, est_axis = rates.estimates(rows, cm.SCN_TIMES)
        s = stored[(stored.dataset == "SCN neuron") & (stored.plane == plane)].set_index("estimator")
        check(abs(s.loc["mean", "estimate"] - est_mean) < 2e-3 and abs(s.loc["axis", "estimate"] - est_axis) < 2e-3,
              f"SCN neuron {plane}: rates {est_mean:.2f} (mean) and {est_axis:.2f} (axis) match rates.csv")
    main = stored[(stored.dataset == "SCN neuron") & (stored.plane == "dynamic")].set_index("estimator")
    check(main.loc["mean", "boot_low"] <= 15.2 and main.loc["mean", "boot_high"] >= 15.0,
          "SCN neurons: the mean-direction interval contains the truth band 15.0-15.2 deg/h")
    check(main.loc["axis", "boot_low"] <= 7.6 and main.loc["axis", "boot_high"] >= 7.5,
          "SCN neurons: the axis interval contains half the clock rate (7.5-7.6 deg/h)")


def replays():
    stored = pd.read_csv(cm.RESULTS / "design-replays.csv.gz")
    table = pd.read_csv(cm.DERIVED / "scn-plane-neuron.csv.gz")
    z_all = table["dyn_re"].to_numpy() + 1j * table["dyn_im"].to_numpy()
    tcell = table["time"].to_numpy()
    pilot = (table["part"] == "pilot").to_numpy()
    centre = np.mean([z_all[pilot & (tcell == t)].mean() for t in cm.SCN_TIMES])
    signals = list(designs.SIGNALS)
    for schedule in ((14, 18, 54), (14, 26, 38, 50)):
        for signal in ("mean",):
            size = 100
            K = len(schedule)
            centers, radii, pcenters, pradii = [], [], [], []
            for t in schedule:
                s_index, t_index, n_index = signals.index(signal), cm.SCN_TIMES.index(t), designs.NS.index(size)
                rng = np.random.default_rng(cm.seed(2, s_index, t_index, n_index))
                pool = z_all[~pilot & (tcell == t)]
                idx = rng.permuted(np.tile(np.arange(len(pool)), (designs.REPLAYS, 1)), axis=1)[:, :size]
                value, cov = designs.statistic(signal, pool[idx], centre)
                model_value, model_cov = designs.pilot_model(signal, z_all[pilot & (tcell == t)], centre)
                chol = np.linalg.cholesky(model_cov / size + 1e-15 * np.eye(2))
                normals = rng.standard_normal((designs.MC, 2)) @ chol.T
                draws = model_value + normals[:, 0] + 1j * normals[:, 1]
                c, r = cm.cone_arcs(value, cov, size, cm.ALPHA / K, designs.SIGNALS[signal]["period"])
                pc, pr = cm.cone_arcs(draws, np.broadcast_to(model_cov, (designs.MC, 2, 2)), size, cm.ALPHA / K,
                                      designs.SIGNALS[signal]["period"])
                centers.append(c), radii.append(r), pcenters.append(pc), pradii.append(pr)
            times = np.asarray(schedule, float) - schedule[0]
            observed = designs.events(np.column_stack(centers), np.column_stack(radii), times, signal)
            predicted = designs.events(np.column_stack(pcenters), np.column_stack(pradii), times, signal)
            row = stored[(stored.schedule == "-".join(map(str, schedule))) & (stored.signal == signal) & (stored.n == size)
                         & (stored.tolerance == "none")].iloc[0]
            same = all(abs(row[f"observed {k}"] - round(v, 4)) < 1e-9 for k, v in observed.items()) and \
                all(abs(row[f"predicted {k}"] - round(v, 4)) < 1e-9 for k, v in predicted.items())
            check(same, f"replays and predictions for {schedule} (n = {size}, {signal}) reproduced exactly")
            # exact aliasing for daily pairs, tested directly on the same arcs
    for pair in ((14, 38), (18, 42), (22, 46), (26, 50), (30, 54), (34, 58)):
        arcs = []
        for t in pair:
            pool = z_all[~pilot & (tcell == t)]
            rng = np.random.default_rng(cm.seed(9, t))
            idx = rng.permuted(np.tile(np.arange(len(pool)), (500, 1)), axis=1)[:, :200]
            value, cov = designs.statistic("mean", pool[idx], centre)
            arcs.append(cm.cone_arcs(value, cov, 200, cm.ALPHA / 2, 2 * np.pi))
        centers = np.column_stack([a[0] for a in arcs])
        radii = np.column_stack([a[1] for a in arcs])
        acc = cm.accepts(centers, radii, np.array([0.0, 24.0]), np.deg2rad([15.0, 0.0, 30.0]), 2 * np.pi)
        check(np.array_equal(acc[:, 0], acc[:, 1]) and np.array_equal(acc[:, 0], acc[:, 2]),
              f"collections {pair}: 15, 0 and 30 deg/h accepted together in all 500 replays (exact alias)")
    psi = cm.psi_profile([15.0, -15.0], [0.0, 24.0], [1.0, 1.0], 1)
    check(np.allclose(psi, 0, atol=1e-12), "separation of the mean direction at 15 deg/h is zero for a 24-h gap")


def fly_dispersion():
    stored = pd.read_csv(cm.RESULTS / "fly-plate-dispersion.csv")
    table = pd.read_csv(cm.DERIVED / "fly-plane-DD.csv.gz", dtype={"group": str})
    cells = cm.load_fly("DD")
    z = table["dyn_re"].to_numpy() + 1j * table["dyn_im"].to_numpy()
    t = table["time"].to_numpy()
    plates = cells["plate"].to_numpy()
    for signal in ("mean", "axis"):
        total, df = 0.0, 0
        for time in cm.FLY_TIMES:
            sel = t == time
            D, d, _ = fly.dispersion(fly.per_cell(z[sel], plates[sel], signal), plates[sel])
            total, df = total + D, df + d
        row = stored[(stored.condition == "DD") & (stored.plane == "dynamic") & (stored.signal == signal)
                     & (stored.time.astype(str) == "all")].iloc[0]
        check(abs(row.dispersion - round(total / df, 3)) < 1e-9, f"fly DD {signal} plate dispersion {total / df:.2f} reproduced")
    m = stored[(stored.time.astype(str) == "all") & (stored.plane == "dynamic")]
    for condition in ("LD", "DD"):
        mm = m[(m.condition == condition) & (m.signal == "mean")].dispersion.iloc[0]
        aa = m[(m.condition == condition) & (m.signal == "axis")].dispersion.iloc[0]
        check(mm > aa > 1, f"fly {condition}: plate offsets inflate the mean ({mm:.1f}) more than the axis ({aa:.1f})")


def headline():
    nm = pd.read_csv(cm.RESULTS / "design-named.csv")
    sel = nm[(nm.signal == "mean") & (nm.tolerance == "declared") & (nm.event == "excl all") & (nm.K == 3) & (nm.n == 200)]
    pps = sel[sel.design == "max-min separation"].observed.iloc[0]
    equal = sel[sel.design.str.startswith("equal")].observed.max()
    check(pps > 0.8 and equal < 0.1, f"n = 200, 3 collections: max-min PPS {pps:.3f} against best equal spacing {equal:.3f}")
    daily = nm[(nm.signal == "mean") & (nm.design == "equal 24 h") & (nm.event == "excl far") & (nm.tolerance == "declared")]
    check(daily.observed.max() < 0.01, f"daily pairs exclude the far rivals in at most {daily.observed.max():.3f} of replays")
    cal = pd.read_csv(cm.RESULTS / "design-calibration.csv")
    r = cal[(cal.signal == "mean") & (cal.tolerance == "declared") & (cal.event == "excl far")].iloc[0]
    check(r.mae < 0.06 and 0.8 < r.slope < 1.2, f"calibration (mean, declared, far rivals): MAE {r.mae:.3f}, slope {r.slope:.2f}")
    rates_table = pd.read_csv(cm.RESULTS / "rates.csv")
    main = rates_table[(rates_table.dataset == "SCN neuron") & (rates_table.plane == "dynamic") &
                       (rates_table.estimator == "mean")].iloc[0]
    check(np.allclose([main.estimate, main.boot_low, main.boot_high], [15.03, 14.76, 15.34],
                      rtol=0, atol=0.005), "SCN mean estimate and bootstrap limits agree")


if __name__ == "__main__":
    coordinates()
    rate_estimates()
    replays()
    fly_dispersion()
    headline()
    print("all checks passed" if not failures else f"{len(failures)} checks FAILED")
    sys.exit(1 if failures else 0)
