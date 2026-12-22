"""Pilot predictions against destructive outcomes for every schedule on the SCN grid (question 5).

    python -I seq-circadian/designs.py            # about 5 minutes

Data: SCN neurons in the dynamic clock plane (main analysis). The plane, the centre of the
mean direction, the planning moments and the declared tolerances all come from the pilot
(20% of cells); every outcome is computed on the destructive part (80%).

Signals
  mean  direction of the collection mean (period 360 deg); truth 15.0-15.2 deg/h; rivals
        arrhythmic 0, period 30 h 12, period 18 h 20, 12-h harmonic 30 deg/h;
  axis  covariance axis (period 180 deg; offset-invariant); it turns once per two cycles
        when cell-to-cell variance tracks expression level, so the truth is half the clock
        rate (7.5-7.6 deg/h) and the same biological rivals are 0, 6, 10 and 15 deg/h.
Schedules: all 2-, 3- and 4-collection subsets of the 12 collection times.
Sets: per-collection Wald arcs from the sandwich covariance (Bonferroni alpha/K) projected
onto the rate (the procedure of the RPE1 replays), without and with the tolerance declared
from the pilot (half the shortest arc covering the pilot angles about the pilot's own
rate at the scheduled times).
Prediction: the same sets computed from Monte Carlo statistics drawn from the pilot
moment model N(pilot moment, pilot per-cell covariance / n).
Replays: n cells per collection drawn without replacement from the destructive part
(cells of different collections are different cells by construction).
"""
import sys
import time
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as cm  # noqa: E402

NS = (25, 50, 100, 200, 400)
REPLAYS = 1000
MC = 1000
SIGNALS = {
    "mean": dict(period=2 * np.pi, period_deg=360.0, truth=(15.0, 15.2),
                 rivals={"arrhythmic": 0.0, "period 30 h": 12.0, "period 18 h": 20.0, "12-h harmonic": 30.0}),
    "axis": dict(period=np.pi, period_deg=180.0, truth=(7.5, 7.6),
                 rivals={"arrhythmic": 0.0, "period 30 h": 6.0, "period 18 h": 10.0, "12-h harmonic": 15.0}),
}
TIMES = cm.SCN_TIMES
TRUTH_POINTS = 5


def statistic(signal, z, centre):
    """Per-replay statistic and its per-cell covariance; z has shape (R, n)."""
    if signal == "mean":
        value = z.mean(axis=1) - centre
        c = z - z.mean(axis=1, keepdims=True)
    else:
        c0 = z - z.mean(axis=1, keepdims=True)
        e = c0 ** 2
        value = e.mean(axis=1)
        c = e - value[:, None]
    re, im = c.real, c.imag
    cov = np.stack([np.stack([np.mean(re * re, 1), np.mean(re * im, 1)], -1),
                    np.stack([np.mean(re * im, 1), np.mean(im * im, 1)], -1)], -2)
    return value, cov


def pilot_model(signal, z, centre):
    value, cov = statistic(signal, z[None, :], centre)
    return value[0], cov[0]


def events(centers, radii, times, signal, tolerance_deg=0.0):
    spec = SIGNALS[signal]
    truth = np.deg2rad(np.linspace(*spec["truth"], TRUTH_POINTS))
    rivals = np.deg2rad(np.array(list(spec["rivals"].values())))
    widened = np.minimum(spec["period"] / 2, radii + np.deg2rad(tolerance_deg) * (1 if signal == "axis" else 1))
    accepted = cm.accepts(centers, widened, np.asarray(times, float), np.r_[truth, rivals], spec["period"])
    kept = accepted[:, :TRUTH_POINTS].any(axis=1)
    out = {"kept": kept}
    excluded = ~accepted[:, TRUTH_POINTS:]
    for j, name in enumerate(spec["rivals"]):
        out[f"excl {name}"] = kept & excluded[:, j]
    out["excl far"] = kept & excluded[:, 0] & excluded[:, 3]
    out["excl near"] = kept & excluded[:, 1] & excluded[:, 2]
    out["excl all"] = kept & excluded.all(axis=1)
    return {k: float(v.mean()) for k, v in out.items()}


def main():
    start = time.time()
    table = pd.read_csv(cm.DERIVED / "scn-plane-neuron.csv.gz")
    z_all = table["dyn_re"].to_numpy() + 1j * table["dyn_im"].to_numpy()
    tcell = table["time"].to_numpy()
    pilot = (table["part"] == "pilot").to_numpy()
    centre = np.mean([z_all[pilot & (tcell == t)].mean() for t in TIMES])
    pools = {t: z_all[~pilot & (tcell == t)] for t in TIMES}
    pilots = {t: z_all[pilot & (tcell == t)] for t in TIMES}
    # pilot rates (all 12 pilot collections) and pilot angles for declared tolerances
    pilot_rows = []
    for t in TIMES:
        m = cm.mean_stats(pilots[t], centre)
        a = cm.axis_stats(pilots[t])
        pilot_rows.append(dict(time=t, n=len(pilots[t]), M=m["M"], Z=a["Z"], vperp_mean=m["vperp"], vperp_axis=a["vperp"],
                               p_cell=m["p_cell"], q_cell=a["q_cell"]))
    M = np.array([r["M"] for r in pilot_rows])
    Z = np.array([r["Z"] for r in pilot_rows])
    n = np.array([r["n"] for r in pilot_rows], float)
    pilot_rate = {"mean": cm.argmax_rate(M, n * np.abs(M) / np.array([r["vperp_mean"] for r in pilot_rows]), TIMES, 1),
                  "axis": cm.argmax_rate(Z, n * np.abs(Z) / np.array([r["vperp_axis"] for r in pilot_rows]), TIMES, 2)}
    pilot_angle = {"mean": np.degrees(np.angle(M)), "axis": np.degrees(np.angle(Z)) / 2}
    pilot_info = {"mean": np.array([r["p_cell"] for r in pilot_rows]), "axis": np.array([r["q_cell"] for r in pilot_rows])}
    print(f"pilot rates: mean {pilot_rate['mean']:.2f}, axis {pilot_rate['axis']:.2f} deg/h", flush=True)

    # per-collection replay and Monte Carlo statistics, reused by every schedule
    arcs = {}
    for s_index, signal in enumerate(SIGNALS):
        period = SIGNALS[signal]["period"]
        for t_index, t in enumerate(TIMES):
            model_value, model_cov = pilot_model(signal, pilots[t], centre)
            for n_index, size in enumerate(NS):
                rng = np.random.default_rng(cm.seed(2, s_index, t_index, n_index))
                pool = pools[t]
                if size > len(pool):
                    continue
                idx = rng.permuted(np.tile(np.arange(len(pool)), (REPLAYS, 1)), axis=1)[:, :size]
                value, cov = statistic(signal, pool[idx], centre)
                chol = np.linalg.cholesky(model_cov / size + 1e-15 * np.eye(2))
                normals = rng.standard_normal((MC, 2)) @ chol.T
                draws = model_value + normals[:, 0] + 1j * normals[:, 1]
                for K in (2, 3, 4):
                    alpha = cm.ALPHA / K
                    arcs[signal, t, size, K, "observed"] = cm.cone_arcs(value, cov, size, alpha, period)
                    arcs[signal, t, size, K, "predicted"] = cm.cone_arcs(draws, np.broadcast_to(model_cov, (MC, 2, 2)), size,
                                                                       alpha, period)
    print(f"statistics ready ({time.time() - start:.0f} s)", flush=True)

    rows = []
    schedules = [s for K in (2, 3, 4) for s in combinations(TIMES, K)]
    for schedule in schedules:
        K = len(schedule)
        times = np.asarray(schedule, float) - schedule[0]
        index = [TIMES.index(t) for t in schedule]
        for signal, spec in SIGNALS.items():
            declared = cm.required_tolerance(pilot_angle[signal][index], np.asarray(schedule, float), pilot_rate[signal],
                                             spec["period_deg"])
            harmonic = 1 if signal == "mean" else 2
            info = pilot_info[signal][index]
            gaps = np.array(list(spec["rivals"].values())) - np.mean(spec["truth"])
            psi_cell = cm.psi_profile(gaps, times, info, harmonic)
            for size in NS:
                if any((signal, t, size, K, "observed") not in arcs for t in schedule):
                    continue
                for tolerance_name, tolerance in (("none", 0.0), ("declared", declared)):
                    record = dict(schedule="-".join(f"{t}" for t in schedule), K=K, span=schedule[-1] - schedule[0],
                                  min_gap=int(np.min(np.diff(schedule))), signal=signal, n=size, tolerance=tolerance_name,
                                  tolerance_deg=round(tolerance, 2),
                                  psi_min_per_cell=round(float(psi_cell.min()), 6),
                                  psi_far_per_cell=round(float(min(psi_cell[0], psi_cell[3])), 6),
                                  psi_near_per_cell=round(float(min(psi_cell[1], psi_cell[2])), 6),
                                  overlap_far=round(min(cm.overlap_threshold(times, abs(g), spec["period_deg"])
                                                        for g in gaps[[0, 3]]), 2),
                                  overlap_near=round(min(cm.overlap_threshold(times, abs(g), spec["period_deg"])
                                                         for g in gaps[[1, 2]]), 2))
                    for kind in ("observed", "predicted"):
                        centers = np.column_stack([arcs[signal, t, size, K, kind][0] for t in schedule])
                        radii = np.column_stack([arcs[signal, t, size, K, kind][1] for t in schedule])
                        for key, value in events(centers, radii, times, signal, tolerance).items():
                            record[f"{kind} {key}"] = round(value, 4)
                    rows.append(record)
    out = pd.DataFrame(rows)
    out.to_csv(cm.RESULTS / "design-replays.csv.gz", index=False, compression="gzip")
    pd.DataFrame([dict(signal=s, pilot_rate=round(pilot_rate[s], 3)) for s in SIGNALS]).to_csv(
        cm.RESULTS / "design-pilot.csv", index=False)
    print(f"wrote design-replays.csv.gz: {len(out)} rows ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
