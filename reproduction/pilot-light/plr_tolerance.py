"""Tolerance-aware, bootstrap-calibrated profile-likelihood sets for the untreated RPE1 destructive replays.

    python pilot-light/plr_tolerance.py              # about 3.5 hours with 3 workers
    python pilot-light/plr_tolerance.py --selftest   # exact-profile and branch-and-bound checks only

The untreated destructive results (main-text Figs. 5 and 6) project per-visit Wald arcs over the
phase with a Bonferroni split across visits, widened by a declared tolerance. Here the same
replays are analysed with the profile-likelihood set of the main-text Methods, made
tolerance-aware: per-visit residuals inside the declared tolerance cost nothing,

    M_eta(v) = max_phi sum_k w_k cos(2 [d_pi(theta_k - phi - v t_k) - eta]_+),
    T(v)     = 2 { max_u M_eta(u) - M_eta(v) },

with visit axis estimates theta_k and weights w_k = q_k / 4 from the sandwich angular information
q_k of the visit's cells (as in drug-robustness/plr_bootstrap.py). M_eta is computed exactly
(plr_kernel.py); for eta = 0 it is |X(v)|, the statistic of the palbociclib analysis.

Rules (fixed before any outcome was computed; identical for every acquisition, origin, schedule
and budget):
  * populations, hashed 20/30/50 split, held-out reference (dense slope of the 30% track subset),
    rivals at +-60 deg/h and both window origins (30 min after mitosis; mitosis) as in
    rpe1-destructive/prospective_prediction.py;
  * replays: the held-out destructive draws, cm.destructive_draws with seed cm.seed(3, a, origin,
    n, 1) and 5,000 replays; the first 2,000 replays of each stream are analysed at n = 50 (all
    acquisitions) and n = 100 (the three acquisitions with at least 300 destructive tracks); for
    the budget scan n = 10, 15, 20, 30 and 40 the same seed formula gives new streams, of which the
    first 1,000 replays are analysed (computing time);
  * rate grid -90 to 90 deg/h in steps of 0.25 deg/h for the maximum; T evaluated exactly at the
    reference and at both rivals;
  * estimate v_hat: grid argmax of M_eta; ties on a tolerance plateau (relative 1e-9) are broken by
    the larger tolerance-free profile |X(u)|, then by the smaller rate;
  * critical value: the ceil(0.95 (B + 1))-th smallest of T*(v_hat) over B = 199 resamples of the
    n cells within each visit (stream cm.seed(61, a, origin, n, middle frame)); the same resamples
    serve every tolerance; the set is {v : T(v) <= c*};
  * declared tolerance (primary): the historical tolerance of pilot-light/ladder.py, i.e. the largest
    required tolerance among the other eight acquisitions at the schedule; sensitivity at n = 50
    and 100: the dense 20% pilot's own tolerance, and no tolerance;
  * schedules (0, m, 72 frames): equal (m = 36), shifted (31), quarter turns (18, 54), the baseline
    dense-pilot plan, the history plan (ladder.py) and the history tolerance-aware plan
    (ladder_tolerance_aware.py), each the plan made for that n; the budget scan uses the n = 50 plans;
  * comparator: Bonferroni-projected sandwich Wald arcs widened by the same tolerance, on the same
    replays (cm.wald_arcs, cm.evaluate); for n = 50 and 100 the Wald analysis of all 5,000 replays
    must reproduce results/ladder-middle-scan.csv exactly before anything else is computed;
  * validity: a method is called valid at an origin and tolerance if its retention of the
    reference is at least 94% (95% minus two Monte Carlo standard errors at 2,000 replays) in
    every acquisition and schedule at n = 50;
  * material improvement: valid, and a median paired gain in dual-rival exclusion over the Wald
    analysis of at least 5 points (n = 50, origin 30 min after mitosis, historical tolerance) for
    the history tolerance-aware plan and both quarter turns, positive in at least 7 of 9
    acquisitions; or median cells per visit for 80% dual exclusion (log-linear interpolation over
    n = 10, 15, 20, 30, 40, 50) lower by at least 20%.

Outputs: pilot-light/results/plr-tolerance.csv (one row per acquisition, origin, n, schedule,
tolerance and method) and plr-tolerance-budget.csv (cells per visit for 80%).
"""
import argparse
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER / "rpe1-destructive"))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as cm  # noqa: E402
import plr_kernel as pk  # noqa: E402
from ladder import historical_inputs  # noqa: E402
from prospective_prediction import FRACTIONS, TRIALS, Pilot  # noqa: E402

RESULTS = HERE / "results"
B = 199
LEVEL = 0.95
K_INDEX = int(np.ceil(LEVEL * (B + 1))) - 1
GRID = np.deg2rad(np.arange(-90.0, 90.0 + 1e-9, 0.25))
REPLAYS = 2000
SCAN_REPLAYS = 1000
SCAN = (10, 15, 20, 30, 40)
CHUNK = 100
FIXED = {"equal": 36, "shifted": 31, "quarter-early": 18, "quarter-late": 54}
PLANS = ("dense-pilot plan", "history plan", "history plan, tolerance-aware")


def plan_middles():
    """{(acquisition, origin, n): {plan: middle frame}} for n = 50 and 100."""
    pub = cm.read_csv(PAPER / "rpe1-destructive" / "results" / "prospective-predictions.csv")
    lad = pd.read_csv(RESULTS / "ladder-rules.csv", dtype={"acquisition": str})
    ta = pd.read_csv(RESULTS / "ladder-tolerance-aware.csv", dtype={"acquisition": str})
    out = {}
    for r in pub:
        if r["schedule"] == "planned":
            out.setdefault((r["acquisition"].zfill(4), int(r["origin"]), int(r["n"])), {})["dense-pilot plan"] = \
                int(r["middle_frame"])
    h = lad[(lad.rule == "historical") & (lad.tolerance == "historical")]
    for r in h.itertuples():
        out[(r.acquisition, int(r.origin), int(r.n))]["history plan"] = int(r.middle_frames)
    t = ta[ta.rule == "history, tolerance-aware"]
    for r in t.itertuples():
        out[(r.acquisition, int(r.origin), int(r.n))]["history plan, tolerance-aware"] = int(r.middle_frame)
    return out


def wald_events(zd, idx, origin, middle, truth, tol):
    frames = (0, middle, 72)
    arcs = [cm.wald_arcs(zd[idx[:, slot], origin + f]) for slot, f in enumerate(frames)]
    centres = np.column_stack([a[0] for a in arcs])
    radii = np.column_stack([a[1] for a in arcs])
    return cm.evaluate(centres, radii, frames, truth, tol)


def plr_events(zd, idx, origin, middle, truth, tolerances, seed_parts):
    """Events (replays, E, 4) and critical values (replays, E) of the tolerance-aware PLR set."""
    frames = (0, middle, 72)
    times = np.asarray(frames) / 12
    targets = np.deg2rad(truth + np.array([0.0, cm.RIVAL, -cm.RIVAL]))
    etas = np.deg2rad(np.asarray(tolerances, float))
    rng = np.random.default_rng(cm.seed(*seed_parts))
    R, _, n = idx.shape
    events = np.empty((R, len(etas), 4), bool)
    crit = np.empty((R, len(etas)))
    for lo in range(0, R, CHUNK):
        block = idx[lo:lo + CHUNK]
        m = len(block)
        values = np.stack([zd[block[:, slot], origin + f] for slot, f in enumerate(frames)], axis=1)  # (m, 3, n)
        theta, q = pk.visit_stats(values)
        boot = rng.integers(n, size=(m, B, 3, n))
        sample = np.take_along_axis(np.broadcast_to(values[:, None], (m, B, 3, n)), boot, axis=3)
        theta_b, q_b = pk.visit_stats(sample)
        T, c, _ = pk.plr_replays(theta, q / 4, theta_b, q_b / 4, times, GRID, targets, etas, K_INDEX)
        kept = T[:, :, 0] <= c[:, :]
        up = kept & (T[:, :, 1] > c)
        low = kept & (T[:, :, 2] > c)
        events[lo:lo + m] = np.stack([kept, up, low, up & low], axis=-1)
        crit[lo:lo + m] = c
    return events, crit


def run(item):
    ai, name, n, origin, middles_by_design, check_rows = item
    tracks = cm.population(name)
    pilot_ids, gold_ids, dest_ids = cm.split(sorted(tracks), FRACTIONS)
    zp = cm.complex_matrix(tracks, pilot_ids, 79)
    zg = cm.complex_matrix(tracks, gold_ids, 79)
    zd = cm.complex_matrix(tracks, dest_ids, 79)
    rows, mismatches = [], []
    gold = cm.dense_line(zg, origin)["slope"]
    dense_pilot = Pilot(zp, origin)
    _, _, hist_tol = historical_inputs(name, origin)
    draw_rng = np.random.default_rng(cm.seed(3, ai, origin, n, 1))
    idx_all = cm.destructive_draws(draw_rng, len(dest_ids), TRIALS, n)
    replays = REPLAYS if n in (50, 100) else SCAN_REPLAYS
    idx = idx_all[:replays]
    designs = middles_by_design
    for middle in sorted(set(designs.values())):
        frames = (0, middle, 72)
        tols = {"historical": hist_tol(frames)}
        if n in (50, 100):
            tols["dense pilot"] = dense_pilot.tolerance(frames)
            tols["none"] = 0.0
            for tol_name, tol in tols.items():        # exact reproduction of the baseline Wald scan
                ref = check_rows.get((origin, middle, tol_name))
                full = wald_events(zd, idx_all, origin, middle, gold, tol).mean(axis=0)
                if ref is None or abs(ref[0] - round(tol, 4)) > 1e-9 or np.max(np.abs(full - ref[1])) > 1e-12:
                    raise RuntimeError(f"Wald reproduction failed: {name} {origin} {n} {middle} {tol_name}")
        names = list(tols)
        plr, crit = plr_events(zd, idx, origin, middle, gold, [tols[t] for t in names],
                               (61, ai, origin, n, middle))
        for e, tol_name in enumerate(names):
            wald = wald_events(zd, idx, origin, middle, gold, tols[tol_name])
            for method, ev in (("PLR", plr[:, e]), ("Wald", wald)):
                base = dict(acquisition=name, origin=origin, n=n, middle_frame=middle,
                            designs=" | ".join(d for d, m in designs.items() if m == middle),
                            tolerance=tol_name, tolerance_deg=float(tols[tol_name]), method=method,
                            replays=replays, overlap_threshold_deg=cm.overlap_threshold(frames),
                            gold_slope_deg_h=gold)
                base.update({ev_name: float(v) for ev_name, v in zip(cm.EVENTS, ev.mean(axis=0))})
                base["median_critical_value"] = float(np.median(crit[:, e])) if method == "PLR" else np.nan
                rows.append(base)
    return name, n, origin, rows, mismatches


def check_wald(item):
    """Wald analysis of all 5,000 held-out replays must reproduce ladder-middle-scan.csv exactly."""
    ai, name, n, origin, designs, check_rows = item
    tracks = cm.population(name)
    pilot_ids, gold_ids, dest_ids = cm.split(sorted(tracks), FRACTIONS)
    zp = cm.complex_matrix(tracks, pilot_ids, 79)
    zg = cm.complex_matrix(tracks, gold_ids, 79)
    zd = cm.complex_matrix(tracks, dest_ids, 79)
    gold = cm.dense_line(zg, origin)["slope"]
    dense_pilot = Pilot(zp, origin)
    _, _, hist_tol = historical_inputs(name, origin)
    idx_all = cm.destructive_draws(np.random.default_rng(cm.seed(3, ai, origin, n, 1)), len(dest_ids), TRIALS, n)
    for middle in sorted(set(designs.values())):
        frames = (0, middle, 72)
        for tol_name, tol in (("historical", hist_tol(frames)), ("dense pilot", dense_pilot.tolerance(frames)),
                              ("none", 0.0)):
            ref = check_rows.get((origin, middle, tol_name))
            full = wald_events(zd, idx_all, origin, middle, gold, tol).mean(axis=0)
            if ref is None or abs(ref[0] - round(tol, 4)) > 1e-9 or np.max(np.abs(full - ref[1])) > 1e-12:
                raise RuntimeError(f"Wald reproduction failed: {name} {origin} {n} {middle} {tol_name}")


def selftest():
    rng = np.random.default_rng(7)
    t = np.array([0.0, 2.5, 6.0])
    phis = np.linspace(0, np.pi, 100001, endpoint=False)
    worst = 0.0
    for _ in range(500):
        theta, w = rng.uniform(0, np.pi, 3), rng.uniform(0.1, 20, 3)
        u, eta = rng.uniform(-1.5, 1.5), rng.choice([0.0, rng.uniform(0, 0.6)])
        d = np.abs((theta[None] - phis[:, None] - u * t[None] + np.pi / 2) % np.pi - np.pi / 2)
        brute = (w * np.cos(2 * np.maximum(d - eta, 0))).sum(axis=1).max()
        exact = pk.profile_at(theta, w, t, u, eta)
        if exact < brute - 1e-9:
            raise AssertionError("exact profile below a phase-grid value")
        worst = max(worst, exact - brute)
    print(f"exact profile vs 1e5-point phase grid: largest excess {worst:.2e}")
    for _ in range(200):
        theta, w = rng.uniform(0, np.pi, 3), rng.uniform(1, 30, 3)
        eta = rng.choice([0.0, rng.uniform(0, 0.5)])
        full = max(pk.profile_at(theta, w, t, u, eta) for u in GRID)
        th, bw = theta[None], w[None]
        T, _, _ = pk.plr_replays(th, bw, th[:, None].repeat(2, 1), bw[:, None].repeat(2, 1), t, GRID,
                                 np.zeros(3), np.array([eta]), 0)
        top = T[0, 0, 0] / 2 + pk.profile_at(theta, w, t, 0.0, eta)
        if abs(top - full) > 1e-9:
            raise AssertionError("branch and bound missed the grid maximum")
    print("branch and bound equals exhaustive grid maximum in 200 random cases")


def cells_for_80(ns, ys):
    ns, ys = np.asarray(ns, float), np.asarray(ys, float)
    hit = np.flatnonzero(ys >= 0.8)
    if not len(hit):
        return np.inf
    j = hit[0]
    if j == 0:
        return ns[0]
    return math.exp(math.log(ns[j - 1]) + (0.8 - ys[j - 1]) / (ys[j] - ys[j - 1]) * (math.log(ns[j]) - math.log(ns[j - 1])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--check-only", action="store_true", help="only the Wald reproduction check")
    args = parser.parse_args()
    selftest()
    if args.selftest:
        return
    start = time.time()
    plans = plan_middles()
    scan = pd.read_csv(RESULTS / "ladder-middle-scan.csv", dtype={"acquisition": str})
    items = []
    for ai, name in enumerate(cm.ACQUISITIONS):
        pool = len(cm.split(sorted(cm.population(name)), FRACTIONS)[2])
        for n in (50, 100) + SCAN:
            if 3 * n > pool or (n == 100 and pool < 300):
                continue
            plan_n = n if n in (50, 100) else 50
            for origin in cm.ORIGINS:
                middles = dict(FIXED, **plans[(name, origin, plan_n)])
                check = {}
                if n in (50, 100):
                    s = scan[(scan.acquisition == name) & (scan.n == n)]
                    for r in s.itertuples():
                        check[(int(r.origin), int(r.middle_frame), r.tolerance)] = (
                            float(r.tolerance_deg), np.array([r.kept, r.kept_excl_up, r.kept_excl_lo, r.kept_excl_both]))
                items.append((ai, name, n, origin, middles, check))
    items.sort(key=lambda it: (it[2] not in (50, 100), -it[2], it[3]))
    if args.check_only:
        for it in items:
            if it[2] in (50, 100):
                check_wald(it)
        print("Wald analysis of all 5,000 held-out replays reproduces ladder-middle-scan.csv exactly")
        return
    rows, mismatches = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, n, origin, r, mm in pool.map(run, items):
            rows += r
            mismatches += mm
            print(f"{name} n={n} origin {origin} done ({time.time() - start:.0f} s)", flush=True)
    if mismatches:
        raise SystemExit(f"Wald reproduction failed for {mismatches}")
    print("Wald analysis of all 5,000 held-out replays reproduces ladder-middle-scan.csv exactly")
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "plr-tolerance.csv", index=False)

    budget = []
    hist = out[out.tolerance == "historical"]
    for (name, origin, middle, method), g in hist.groupby(["acquisition", "origin", "middle_frame", "method"]):
        g = g[g.n <= 50].sort_values("n")
        if len(g) < 6:
            continue
        budget.append(dict(acquisition=name, origin=origin, middle_frame=middle, method=method,
                           designs=g.designs.iloc[-1], cells_80=cells_for_80(g.n, g.kept_excl_both),
                           min_kept=float(g.kept.min())))
    pd.DataFrame(budget).to_csv(RESULTS / "plr-tolerance-budget.csv", index=False)
    print(f"Finished in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
