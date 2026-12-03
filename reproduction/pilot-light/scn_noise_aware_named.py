"""Noise-aware per-collection tolerances for the named SCN triples (original 20% pilot).

    python pilot-light/scn_noise_aware_named.py

Supplementary Note 11 compares the information-weighted PPS triple (CT14, 18, 54) with the
normalized weighted spectral window (CT14, 22, 54) and the best equispaced triple (CT14, 34, 54).
This script evaluates all three with the noise-aware per-collection tolerance of
pilot-light/scn_tolerance.py (eta_k = max(0, |r_k| - 1.645 se_k)), on exactly the held-out replay
draws of that script (seed cm.seed(2, 0, collection index, budget index); 1,000 replays), and with no
tolerance and the schedule's declared tolerance, which must reproduce
seq-circadian/results/design-replays.csv.gz exactly. Output:
pilot-light/results/scn-noise-aware-named.csv.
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
import scn_tolerance as st  # noqa: E402
from plane import Standardizer, dynamic_plane  # noqa: E402

SCHEDULES = {"PPS, information-weighted": (14, 18, 54), "normalized weighted window": (14, 22, 54),
             "best equispaced triple": (14, 34, 54)}
BUDGETS = (25, 50, 100, 200, 400)
K = 3


def main():
    table = cm.load_scn("neuron")
    keys = (table["sample"].astype(str) + ":" + table["barcode"].astype(str)).tolist()
    pilot = cm.hashed_fraction(keys) < 0.2
    X, depth = cm.log_expression(table, cm.CLOCK_MOUSE)
    tcell = table["ct"].to_numpy()
    standardize = Standardizer(X[pilot], depth[pilot])
    S = standardize(X, depth)
    loadings, _, _ = dynamic_plane(S[pilot], tcell[pilot], cm.CLOCK_MOUSE, cm.CANONICAL_MOUSE)
    z = S @ loadings
    centre = np.mean([z[pilot & (tcell == t)].mean() for t in sp.TIMES])
    stats, rate, angles, _ = sp.plan(z[pilot], tcell[pilot], centre)
    pools = {t: z[~pilot & (tcell == t)] for t in sp.TIMES}
    published = pd.read_csv(PAPER / "seq-circadian" / "results" / "design-replays.csv.gz")
    times_all = list(sp.TIMES)
    rows = []
    for size in BUDGETS:
        n_index = BUDGETS.index(size)
        arcs = {}
        for schedule in SCHEDULES.values():
            for t in schedule:
                if t in arcs:
                    continue
                rng = np.random.default_rng(cm.seed(2, 0, times_all.index(t), n_index))
                pool = pools[t]
                idx = rng.permuted(np.tile(np.arange(len(pool)), (sp.REPLAYS, 1)), axis=1)[:, :size]
                value, cov = sp.statistic(pool[idx], centre)
                arcs[t] = cm.cone_arcs(value, cov, size, cm.ALPHA / K, 2 * np.pi)
        for label, schedule in SCHEDULES.items():
            times = np.asarray(schedule, float) - schedule[0]
            declared = cm.required_tolerance(angles[[times_all.index(t) for t in schedule]],
                                             np.asarray(schedule, float), rate, 360.0)
            eta_k, resid, se = st.noise_aware(stats, list(schedule), rate)
            centers = np.column_stack([arcs[t][0] for t in schedule])
            radii = np.column_stack([arcs[t][1] for t in schedule])
            none = sp.events(centers, radii, times, 0.0)
            dec = sp.events(centers, radii, times, declared)
            noise = st.events_per_collection(centers, radii, times, eta_k)
            name = "-".join(map(str, schedule))
            ref = published[(published.signal == "mean") & (published.K == K) & (published.n == size)
                            & (published.schedule == name)].set_index("tolerance")
            for tol, ev in (("none", none), ("declared", dec)):
                if abs(ref.loc[tol, "observed excl all"] - ev["excl_all"]) > 1e-9:
                    raise SystemExit(f"baseline replay not reproduced: {name} n={size} {tol}")
            rows.append(dict(design=label, schedule=name, n=size, pilot_rate_deg_h=round(rate, 4),
                             declared_tolerance_deg=round(declared, 2),
                             noiseaware_tolerances_deg=" ".join(f"{e:.2f}" for e in eta_k),
                             pilot_abs_residuals_deg=" ".join(f"{e:.2f}" for e in resid),
                             pilot_angle_se_deg=" ".join(f"{e:.2f}" for e in se),
                             none_kept=none["kept"], none_excl_all=none["excl_all"],
                             declared_kept=dec["kept"], declared_excl_all=dec["excl_all"],
                             noiseaware_kept=noise["kept"], noiseaware_excl_all=noise["excl_all"]))
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "results" / "scn-noise-aware-named.csv", index=False)
    print("baseline no-tolerance and declared-tolerance outcomes reproduced exactly")
    print(out[out.n == 200][["design", "schedule", "noiseaware_tolerances_deg", "none_excl_all",
                             "declared_excl_all", "noiseaware_excl_all"]].to_string(index=False))


if __name__ == "__main__":
    main()
