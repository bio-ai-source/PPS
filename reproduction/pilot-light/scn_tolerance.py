"""Noise-aware declared tolerance for small SCN sequencing pilots.

    python -I pilot-light/scn_tolerance.py          # about 10 minutes

scn_pilot.py declares one tolerance per schedule: half the shortest arc covering the pilot
mean-direction angles about the pilot rate at the scheduled collections. A small pilot inflates
it through its own sampling noise, and one uninformative collection (CT58, whose mean lies at
the rotation centre) inflates it for every collection of a schedule. One alternative was fixed
before any outcome was computed and is reported next to the published rule:

  noise-aware, per collection   r_k = pilot residual of collection k's mean direction about the
                                pilot rate, with the information-weighted pilot phase
                                arg sum_k w_k M_k exp(-i v_P t_k) over the scheduled collections
                                (w_k = n_k |M_k| / vperp_k, the weights of the pilot rate fit);
                                se_k = 2 / sqrt(n_k p_k), the pilot standard error of that angle
                                (p_k the per-cell information of the mean direction);
                                eta_k = max(0, |r_k| - 1.645 se_k), and each collection's arc is
                                widened by its own eta_k.

Everything else is identical to scn_pilot.py: the same pilots (2.5%, 5%, 10%: ten each; the
published 20% pilot), the same planning, schedules (information-weighted and weight-blind max-min
PPS for K = 2, 3, 4), the same held-out cells and replay draws, n = 100, 200, 400 neurons per
collection, 1,000 replays, Bonferroni sandwich Wald arcs. The script first reproduces every
published column of results/scn-pilot-size.csv exactly.

Output: pilot-light/results/scn-pilot-tolerance.csv (published columns plus the noise-aware rule).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER / "seq-circadian"))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as cm  # noqa: E402
import scn_pilot as sp  # noqa: E402
from plane import Standardizer, dynamic_plane  # noqa: E402

Z_ONE_SIDED = 1.645


def events_per_collection(centers, radii, times, tol_deg):
    """As scn_pilot.events, with a (K,) vector of per-collection tolerances (degrees)."""
    truth = np.deg2rad(np.linspace(*sp.TRUTH, sp.TRUTH_POINTS))
    rivals = np.deg2rad(sp.RIVALS)
    widened = np.minimum(np.pi, radii + np.deg2rad(np.asarray(tol_deg, float))[None, :])
    accepted = cm.accepts(centers, widened, np.asarray(times, float), np.r_[truth, rivals], 2 * np.pi)
    kept = accepted[:, :sp.TRUTH_POINTS].any(axis=1)
    excluded = ~accepted[:, sp.TRUTH_POINTS:]
    return dict(kept=float(kept.mean()), excl_far=float((kept & excluded[:, 0] & excluded[:, 3]).mean()),
                excl_all=float((kept & excluded.all(axis=1)).mean()))


def noise_aware(stats, schedule, rate):
    """Per-collection tolerances eta_k (deg), residuals |r_k| and standard errors se_k (deg)."""
    M = np.array([stats[t]["M"] for t in schedule])
    n = np.array([stats[t]["n"] for t in schedule], float)
    vperp = np.array([stats[t]["vperp"] for t in schedule])
    p = np.array([stats[t]["p"] for t in schedule])
    t = np.asarray(schedule, float)
    w = n * np.abs(M) / vperp
    rot = np.exp(-1j * np.deg2rad(rate) * t)
    phase = np.angle(np.sum(w * M * rot))
    r = np.degrees(np.angle(M * rot * np.exp(-1j * phase)))
    se = np.degrees(2 / np.sqrt(n * p))
    return np.maximum(0.0, np.abs(r) - Z_ONE_SIDED * se), np.abs(r), se


def main():
    table = cm.load_scn("neuron")
    keys = (table["sample"].astype(str) + ":" + table["barcode"].astype(str)).tolist()
    u_part = cm.hashed_fraction(keys)
    base_pilot = u_part < 0.2
    X, depth = cm.log_expression(table, cm.CLOCK_MOUSE)
    tcell = table["ct"].to_numpy()
    rows = []
    for fraction in sp.FRACTIONS:
        for rep in range(sp.REPEATS if fraction < 0.2 else 1):
            if fraction < 0.2:
                u_sub = cm.hashed_fraction([f"pilot-size:{rep}:" + k for k in keys])
                pilot = base_pilot & (u_sub < fraction / 0.2)
            else:
                pilot = base_pilot
            standardize = Standardizer(X[pilot], depth[pilot])
            S = standardize(X, depth)
            loadings, _, _ = dynamic_plane(S[pilot], tcell[pilot], cm.CLOCK_MOUSE, cm.CANONICAL_MOUSE)
            z = S @ loadings
            centre = np.mean([z[pilot & (tcell == t)].mean() for t in sp.TIMES])
            stats, rate, angles, choice = sp.plan(z[pilot], tcell[pilot], centre)
            pools = {t: z[~base_pilot & (tcell == t)] for t in sp.TIMES}
            arcs = {}
            needed = sorted({i for s in choice.values() for i in s})
            for t_index in needed:
                t = sp.TIMES[t_index]
                model_value, model_cov = sp.statistic(stats[t]["z"][None, :], centre)
                for n_index, size in enumerate((25, 50, 100, 200, 400)):
                    if size not in sp.NS:
                        continue
                    rng = np.random.default_rng(cm.seed(2, 0, t_index, n_index))
                    pool = pools[t]
                    idx = rng.permuted(np.tile(np.arange(len(pool)), (sp.REPLAYS, 1)), axis=1)[:, :size]
                    value, cov = sp.statistic(pool[idx], centre)
                    chol = np.linalg.cholesky(model_cov[0] / size + 1e-15 * np.eye(2))
                    normals = rng.standard_normal((sp.MC, 2)) @ chol.T
                    draws = model_value[0] + normals[:, 0] + 1j * normals[:, 1]
                    for K in (2, 3, 4):
                        arcs[t, size, K, "observed"] = cm.cone_arcs(value, cov, size, cm.ALPHA / K, 2 * np.pi)
                        arcs[t, size, K, "predicted"] = cm.cone_arcs(draws, np.broadcast_to(model_cov[0], (sp.MC, 2, 2)),
                                                                   size, cm.ALPHA / K, 2 * np.pi)
            for (K, rule), s in choice.items():
                schedule = [sp.TIMES[i] for i in s]
                times = np.asarray(schedule, float) - schedule[0]
                declared = cm.required_tolerance(angles[list(s)], np.asarray(schedule, float), rate, 360.0)
                eta_k, resid, se = noise_aware(stats, schedule, rate)
                info = np.array([stats[t]["p"] for t in schedule])
                for size in sp.NS:
                    record = dict(pilot_fraction=fraction, repeat=rep, pilot_cells=int(pilot.sum()),
                                  pilot_cells_per_collection=round(pilot.sum() / len(sp.TIMES), 1), K=K, rule=rule,
                                  schedule="-".join(map(str, schedule)), n=size, pilot_rate=round(rate, 3),
                                  tolerance_deg=round(declared, 2),
                                  psi_min_per_cell=round(float(cm.psi_profile(sp.RIVALS - np.mean(sp.TRUTH), times, info, 1).min()), 5))
                    for kind in ("observed", "predicted"):
                        centers = np.column_stack([arcs[t, size, K, kind][0] for t in schedule])
                        radii = np.column_stack([arcs[t, size, K, kind][1] for t in schedule])
                        for tol_name, tol in (("none", 0.0), ("declared", declared)):
                            for key, value in sp.events(centers, radii, times, tol).items():
                                record[f"{kind}_{tol_name}_{key}"] = round(value, 4)
                        for key, value in events_per_collection(centers, radii, times, eta_k).items():
                            record[f"{kind}_noiseaware_{key}"] = round(value, 4)
                    record.update(noiseaware_tolerances_deg=" ".join(f"{e:.2f}" for e in eta_k),
                                  noiseaware_max_deg=round(float(eta_k.max()), 2),
                                  pilot_abs_residuals_deg=" ".join(f"{e:.2f}" for e in resid),
                                  pilot_angle_se_deg=" ".join(f"{e:.2f}" for e in se))
                    rows.append(record)
            print(f"fraction {fraction} repeat {rep} done", flush=True)
    out = pd.DataFrame(rows)
    published = pd.read_csv(sp.RESULTS / "scn-pilot-size.csv")
    common_cols = list(published.columns)
    if not out[common_cols].reset_index(drop=True).equals(published.reset_index(drop=True)):
        diff = (out[common_cols].reset_index(drop=True) != published.reset_index(drop=True)).any()
        raise SystemExit(f"published columns not reproduced: {list(diff[diff].index)}")
    print("all published columns of scn-pilot-size.csv reproduced exactly")
    out.to_csv(sp.RESULTS / "scn-pilot-tolerance.csv", index=False)
    print(f"wrote {len(out)} rows")


if __name__ == "__main__":
    main()
