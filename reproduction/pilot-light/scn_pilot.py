"""How small can the pilot of a destructive circadian sequencing design be? (mouse SCN neurons)

    python -I pilot-light/scn_pilot.py          # about 10 minutes

Workflow emulated: tissue is collected at all candidate circadian times and stored; a small
number of cells from every stored collection is sequenced (the pilot); PPS then chooses which
collections to sequence deeply and how many cells each needs. Only alias-free pilot
quantities are used for planning: the clock plane (principal directions of pilot collection
means, no collection times), the rotation centre, per-collection information of the mean
direction, and the declared angular tolerance.

Pilots are random subsets of the published 20% pilot part (fractions 2.5%, 5% and 10% of all
neurons; ten independent pilots each, plus the published 20% pilot). The destructive part
(the remaining 80%) and the replay draws are identical to seq-circadian/designs.py, so every
pilot size is scored on the same held-out cells; the 20% pilot reproduces the published
outcomes exactly.

For each pilot: the plane, centre, information and tolerance are refitted; the information-
weighted max-min PPS schedule (four rivals: 0, 12, 20 and 30 deg/h; truth 15.0-15.2 deg/h) is
chosen among all 2-, 3- and 4-collection subsets; and destructive replays (1,000 per budget,
Bonferroni sandwich Wald arcs with the pilot-declared tolerance) score the chosen schedule.
A weight-blind (flat-information) PPS choice is scored alongside for reference.

Output: pilot-light/results/scn-pilot-size.csv
"""
import sys
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER / "seq-circadian"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as cm  # noqa: E402
from plane import Standardizer, dynamic_plane  # noqa: E402

RESULTS = HERE / "results"
FRACTIONS = (0.025, 0.05, 0.10, 0.20)
REPEATS = 10
NS = (100, 200, 400)
REPLAYS = 1000
MC = 1000
TIMES = cm.SCN_TIMES
RIVALS = np.array([0.0, 12.0, 20.0, 30.0])
TRUTH = (15.0, 15.2)
TRUTH_POINTS = 5


def statistic(z, centre):
    value = z.mean(axis=1) - centre
    c = z - z.mean(axis=1, keepdims=True)
    re, im = c.real, c.imag
    cov = np.stack([np.stack([np.mean(re * re, 1), np.mean(re * im, 1)], -1),
                    np.stack([np.mean(re * im, 1), np.mean(im * im, 1)], -1)], -2)
    return value, cov


def events(centers, radii, times, tolerance_deg):
    truth = np.deg2rad(np.linspace(*TRUTH, TRUTH_POINTS))
    rivals = np.deg2rad(RIVALS)
    widened = np.minimum(np.pi, radii + np.deg2rad(tolerance_deg))
    accepted = cm.accepts(centers, widened, np.asarray(times, float), np.r_[truth, rivals], 2 * np.pi)
    kept = accepted[:, :TRUTH_POINTS].any(axis=1)
    excluded = ~accepted[:, TRUTH_POINTS:]
    return dict(kept=float(kept.mean()), excl_far=float((kept & excluded[:, 0] & excluded[:, 3]).mean()),
                excl_all=float((kept & excluded.all(axis=1)).mean()))


def plan(pilot_z, pilot_t, centre):
    """Per-collection pilot statistics, pilot rate and the weighted and flat max-min schedules."""
    stats = {}
    for t in TIMES:
        zz = pilot_z[pilot_t == t]
        m = cm.mean_stats(zz, centre)
        stats[t] = dict(n=len(zz), M=m["M"], vperp=m["vperp"], p=m["p_cell"], cov=None, z=zz)
    M = np.array([stats[t]["M"] for t in TIMES])
    n = np.array([stats[t]["n"] for t in TIMES], float)
    w = n * np.abs(M) / np.array([stats[t]["vperp"] for t in TIMES])
    rate = cm.argmax_rate(M, w, TIMES, 1)
    angles = np.degrees(np.angle(M))
    info = np.array([stats[t]["p"] for t in TIMES])
    gaps = RIVALS - np.mean(TRUTH)
    choice = {}
    for K in (2, 3, 4):
        best_w, best_f = (-1, None), (-1, None)
        for s in combinations(range(len(TIMES)), K):
            times = np.asarray([TIMES[i] for i in s], float)
            weighted = cm.psi_profile(gaps, times - times[0], info[list(s)], 1).min()
            flat = cm.psi_profile(gaps, times - times[0], np.ones(K), 1).min()
            if weighted > best_w[0] + 1e-12:
                best_w = (weighted, s)
            if flat > best_f[0] + 1e-12:
                best_f = (flat, s)
        choice[K, "weighted"] = best_w[1]
        choice[K, "flat"] = best_f[1]
    return stats, rate, angles, choice


def main():
    table = cm.load_scn("neuron")
    keys = (table["sample"].astype(str) + ":" + table["barcode"].astype(str)).tolist()
    u_part = cm.hashed_fraction(keys)
    base_pilot = u_part < 0.2
    X, depth = cm.log_expression(table, cm.CLOCK_MOUSE)
    tcell = table["ct"].to_numpy()
    rows = []
    for fraction in FRACTIONS:
        for rep in range(REPEATS if fraction < 0.2 else 1):
            if fraction < 0.2:
                u_sub = cm.hashed_fraction([f"pilot-size:{rep}:" + k for k in keys])
                pilot = base_pilot & (u_sub < fraction / 0.2)
            else:
                pilot = base_pilot
            standardize = Standardizer(X[pilot], depth[pilot])
            S = standardize(X, depth)
            loadings, _, _ = dynamic_plane(S[pilot], tcell[pilot], cm.CLOCK_MOUSE, cm.CANONICAL_MOUSE)
            z = S @ loadings
            centre = np.mean([z[pilot & (tcell == t)].mean() for t in TIMES])
            stats, rate, angles, choice = plan(z[pilot], tcell[pilot], centre)
            pools = {t: z[~base_pilot & (tcell == t)] for t in TIMES}
            # replay statistics per collection and budget (draws identical to designs.py)
            arcs = {}
            needed = sorted({i for s in choice.values() for i in s})
            for t_index in needed:
                t = TIMES[t_index]
                model_value, model_cov = statistic(stats[t]["z"][None, :], centre)
                for n_index, size in enumerate((25, 50, 100, 200, 400)):
                    if size not in NS:
                        continue
                    rng = np.random.default_rng(cm.seed(2, 0, t_index, n_index))
                    pool = pools[t]
                    idx = rng.permuted(np.tile(np.arange(len(pool)), (REPLAYS, 1)), axis=1)[:, :size]
                    value, cov = statistic(pool[idx], centre)
                    chol = np.linalg.cholesky(model_cov[0] / size + 1e-15 * np.eye(2))
                    normals = rng.standard_normal((MC, 2)) @ chol.T
                    draws = model_value[0] + normals[:, 0] + 1j * normals[:, 1]
                    for K in (2, 3, 4):
                        arcs[t, size, K, "observed"] = cm.cone_arcs(value, cov, size, cm.ALPHA / K, 2 * np.pi)
                        arcs[t, size, K, "predicted"] = cm.cone_arcs(draws, np.broadcast_to(model_cov[0], (MC, 2, 2)),
                                                                   size, cm.ALPHA / K, 2 * np.pi)
            for (K, rule), s in choice.items():
                schedule = [TIMES[i] for i in s]
                times = np.asarray(schedule, float) - schedule[0]
                declared = cm.required_tolerance(angles[list(s)], np.asarray(schedule, float), rate, 360.0)
                info = np.array([stats[t]["p"] for t in schedule])
                for size in NS:
                    record = dict(pilot_fraction=fraction, repeat=rep, pilot_cells=int(pilot.sum()),
                                  pilot_cells_per_collection=round(pilot.sum() / len(TIMES), 1), K=K, rule=rule,
                                  schedule="-".join(map(str, schedule)), n=size, pilot_rate=round(rate, 3),
                                  tolerance_deg=round(declared, 2),
                                  psi_min_per_cell=round(float(cm.psi_profile(RIVALS - np.mean(TRUTH), times, info, 1).min()), 5))
                    for kind in ("observed", "predicted"):
                        centers = np.column_stack([arcs[t, size, K, kind][0] for t in schedule])
                        radii = np.column_stack([arcs[t, size, K, kind][1] for t in schedule])
                        for tol_name, tol in (("none", 0.0), ("declared", declared)):
                            for key, value in events(centers, radii, times, tol).items():
                                record[f"{kind}_{tol_name}_{key}"] = round(value, 4)
                    rows.append(record)
            print(f"fraction {fraction} repeat {rep}: pilot {pilot.sum()} cells, rate {rate:.2f}, "
                  f"K=3 weighted {choice[3, 'weighted']} flat {choice[3, 'flat']}", flush=True)
    out = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS / "scn-pilot-size.csv", index=False)
    print(f"wrote {len(out)} rows")


if __name__ == "__main__":
    main()
