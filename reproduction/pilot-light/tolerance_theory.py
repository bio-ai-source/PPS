"""Theory and replay checks for the resolution condition and pivot calibration (untreated RPE1 destructive replays).

    python pilot-light/tolerance_theory.py resolution      # three-visit resolution condition (minutes)
    python pilot-light/tolerance_theory.py pivot           # pivot-calibrated tolerance sets (about 1 h, 2 workers)
    python pilot-light/tolerance_theory.py --selftest      # inequality and kernel checks only

Part A (resolution). For three visits (0, m, L) whose end visits are aliased for a rival gap h
(hL a multiple of pi), let delta = d_pi(h m) be the alias displacement of the middle visit. With
projected per-visit arcs of half-widths w_k = c_k + eta (sampling arc plus declared tolerance),
joint retention of the reference and exclusion of both rivals at +-h requires

    w_2 + (U - L)/2 < delta,                                    (resolution condition)

where U - L >= 0 is the length of the intersection of the two end-visit arcs in the reference
frame (Supplementary Note 6, Proposition S7). The script evaluates both sides on every held-out
destructive replay (Wald arcs, 5,000 draws at n = 50 and 100, both origins), on the observed
clouds and on the curvature-free 'aligned' diagnostic of Supplementary Note 6, and checks that no
replay succeeds when the condition fails.

Part B (pivot). For a candidate rate v and declared tolerance eta,

    S_eta(v) = min_phi sum_k q_k sin^2([d_pi(theta_k - phi - v t_k) - eta]_+) = 2 {W - M_eta(v)},

with W = sum_k q_k / 4 and M_eta the tolerance-aware profile of plr_kernel.py. If the population
axes lie within eta of a line of slope v, then S_eta(v) <= P = (sum_k q_k - |sum_k q_k
exp(2 i eps_k)|)/2, where eps_k are the sampling errors of the visit axes. P does
not depend on v, on eta or on the curvature of the trajectory, so its within-visit bootstrap
quantile c* calibrates the set {v : S_eta(v) <= c*} at the least favourable configuration. The
script applies this set to the replays and within-visit resamples of
pilot-light/plr_tolerance.py (first 2,000 held-out destructive draws at n = 50 and 100;
B = 199; same random streams) and records the population margin eta - m_D(v_ref) of every setting.

Outputs (pilot-light/results/): resolution-condition.csv, pivot-tolerance.csv.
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

import numba  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as cm  # noqa: E402
import plr_kernel as pk  # noqa: E402
from ladder import historical_inputs  # noqa: E402
from prospective_prediction import FRACTIONS, TRIALS, Pilot  # noqa: E402
from plr_tolerance import B, CHUNK, FIXED, K_INDEX, REPLAYS, plan_middles  # noqa: E402

RESULTS = HERE / "results"
CHI2_2_95 = 5.991464547107979          # chi-square(2) 0.95 quantile: the Gaussian limit of P for K = 3


# ----------------------------------------------------------------------------- Part A
def resolution_terms(centres, radii, frames, truth_deg, eta_deg):
    """w_2, end-arc overlap U - L and the middle-visit alias displacement delta (degrees).

    Centres are expressed in the frame of the reference line (axis minus truth * t), wrapped to
    the end visits' midpoint so that the interval arithmetic of Proposition S7 applies.
    """
    t = np.asarray(frames) / 12
    x = np.rad2deg(centres) - truth_deg * t[None, :]
    base = x[:, [0]]
    x = base + cm.wrap_axis_deg(x - base)                       # residuals relative to visit 1
    w = np.minimum(90.0, np.rad2deg(radii) + eta_deg)
    upper = np.minimum(x[:, 0] + w[:, 0], x[:, 2] + w[:, 2])
    lower = np.maximum(x[:, 0] - w[:, 0], x[:, 2] - w[:, 2])
    overlap = upper - lower
    delta = float(np.abs(cm.wrap_axis_deg(cm.RIVAL * t[1])))
    # Proposition S7 uses interval arithmetic on the axial circle, valid when the end arcs are
    # shorter than a quarter turn and the arcs involved fit within half a turn.
    regular = (w[:, 0] < 45) & (w[:, 2] < 45) & (2 * np.maximum(w[:, 0], w[:, 2]) + 2 * w[:, 1] + delta < 180)
    return w[:, 1], overlap, delta, regular


def resolution_item(item):
    ai, name, n, origin, middles = item
    tracks = cm.population(name)
    pilot_ids, gold_ids, dest_ids = cm.split(sorted(tracks), FRACTIONS)
    zp = cm.complex_matrix(tracks, pilot_ids, 79)
    zg = cm.complex_matrix(tracks, gold_ids, 79)
    zd = cm.complex_matrix(tracks, dest_ids, 79)
    gold = cm.dense_line(zg, origin)
    population = cm.dense_line(zd, origin)
    adjust = gold["intercept"] + gold["slope"] * cm.TIMES - population["angle"]
    dense_pilot = Pilot(zp, origin)
    _, _, hist_tol = historical_inputs(name, origin)
    idx = cm.destructive_draws(np.random.default_rng(cm.seed(3, ai, origin, n, 1)), len(dest_ids), TRIALS, n)
    rows = []
    for design, middle in middles.items():
        frames = (0, middle, 72)
        arcs = [cm.wald_arcs(zd[idx[:, slot], origin + f]) for slot, f in enumerate(frames)]
        centres = np.column_stack([a[0] for a in arcs])
        radii = np.column_stack([a[1] for a in arcs])
        tolerances = {"none": 0.0, "dense pilot": dense_pilot.tolerance(frames), "historical": hist_tol(frames)}
        for data in ("observed", "aligned"):
            c = centres if data == "observed" else centres + np.deg2rad(adjust[list(frames)])[None, :]
            for tol_name, eta in tolerances.items():
                events = cm.evaluate(c, radii, frames, gold["slope"], eta)
                w2, overlap, delta, regular = resolution_terms(c, radii, frames, gold["slope"], eta)
                lhs = w2 + np.maximum(overlap, 0) / 2
                feasible = lhs < delta
                success = events[:, 3]
                if delta > 0 and np.any(success & ~feasible & regular):
                    raise RuntimeError(f"resolution condition violated: {name} {origin} {design} {data} {tol_name}")
                rows.append(dict(
                    acquisition=name, origin=origin, n=n, design=design, middle_frame=middle, data=data,
                    tolerance=tol_name, tolerance_deg=float(eta), delta_deg=delta,
                    overlap_threshold_deg=cm.overlap_threshold(frames),
                    median_w2_deg=float(np.median(w2)), median_sampling_w2_deg=float(np.median(w2 - eta)),
                    median_end_overlap_deg=float(np.median(np.maximum(overlap, 0))),
                    median_lhs_deg=float(np.median(lhs)),
                    condition_met=float(feasible.mean()), w2_below_delta=float(np.mean(w2 < delta)),
                    kept=float(events[:, 0].mean()), kept_excl_both=float(success.mean()),
                    success_given_condition=float(success[feasible].mean()) if feasible.any() else np.nan,
                    regular=float(regular.mean()), successes_outside_regular=int(np.sum(success & ~regular)),
                    violations=int(np.sum(success & ~feasible)),
                    replays=len(idx)))
    return rows


# ----------------------------------------------------------------------------- Part B
@numba.njit(cache=True)
def s_targets(theta, w, times, targets, etas):
    """S_eta at the three target rates: 2 (sum w - M_eta(v)); theta, w (R, K); returns (R, E, 3)."""
    R, K = theta.shape
    E = etas.shape[0]
    out = np.empty((R, E, 3))
    t2 = 2.0 * times
    ws = np.empty(14 * K)
    cu = np.empty(K)
    su = np.empty(K)
    th2 = np.empty(K)
    cth = np.empty(K)
    sth = np.empty(K)
    for r in range(R):
        total = 0.0
        for k in range(K):
            th2[k] = 2.0 * theta[r, k]
            cth[k] = math.cos(th2[k])
            sth[k] = math.sin(th2[k])
            total += w[r, k]
        for e in range(E):
            eta2 = 2.0 * etas[e]
            ce = math.cos(eta2)
            se = math.sin(eta2)
            for j in range(3):
                m = pk._eval(th2, cth, sth, w[r], t2, targets[j], eta2, ce, se, ws, cu, su)
                out[r, e, j] = max(0.0, 2.0 * (total - m))
    return out


def pair_level(d, qa, qb, iters=60):
    """Smallest c with arcsin(min(1, sqrt(c/qa))) + arcsin(min(1, sqrt(c/qb))) >= d (vectorized bisection)."""
    hi = np.maximum(np.maximum(qa, qb), 1e-300)
    lo = np.zeros_like(hi)
    with np.errstate(divide="ignore", invalid="ignore"):
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            ra = np.where(qa > 0, np.arcsin(np.minimum(1.0, np.sqrt(mid / np.where(qa > 0, qa, 1.0)))), np.pi / 2)
            rb = np.where(qb > 0, np.arcsin(np.minimum(1.0, np.sqrt(mid / np.where(qb > 0, qb, 1.0)))), np.pi / 2)
            ok = ra + rb >= d
            hi = np.where(ok, mid, hi)
            lo = np.where(ok, lo, mid)
    return np.where(d <= 0, 0.0, hi)


def pivots(theta, q, theta_b):
    """Bootstrap pivots with the observed weights q (R, K) and resampled axes theta_b (R, B, K).

    eps* = theta* - theta (axial). Returns (P2*, Pinf*) of shape (R, B):
      P2*   = min_delta sum_k q_k sin^2(eps*_k - delta) = (sum q - |sum q exp(2 i eps*)|) / 2,
      Pinf* = min_delta max_k q_k sin^2(eps*_k - delta), via pairwise arc contact (Helly on the line).
    """
    eps = (theta_b - theta[:, None, :] + np.pi / 2) % np.pi - np.pi / 2
    qq = np.broadcast_to(q[:, None, :], eps.shape)
    p2 = (qq.sum(axis=-1) - np.abs(np.sum(qq * np.exp(2j * eps), axis=-1))) / 2
    K = eps.shape[-1]
    pinf = np.zeros(eps.shape[:-1])
    for k in range(K):
        for l in range(k + 1, K):
            d = np.abs((eps[..., k] - eps[..., l] + np.pi / 2) % np.pi - np.pi / 2)
            pinf = np.maximum(pinf, pair_level(d, qq[..., k], qq[..., l]))
    return p2, pinf


def kth(values):
    out = np.sort(values, axis=1)
    return out[:, K_INDEX]


def pivot_events(zd, idx, origin, middle, truth, tolerances, seed_parts):
    """Events (R, E, 4) of the pivot-calibrated sets and their critical values.

    Methods: 'pivot-sum' (S_eta with the bootstrap quantile of P2*), 'pivot-sum-chi2' (S_eta with the
    chi-square(2) quantile) and 'pivot-arcs' (per-visit arcs of half-width eta + arcsin(sqrt(c/q_k))
    projected by Helly's theorem, c the bootstrap quantile of Pinf*). The random stream and its
    consumption are those of plr_tolerance.plr_events, so the resamples are the ones that calibrated
    the profile-likelihood sets of Supplementary Note 7.
    """
    frames = (0, middle, 72)
    times = np.asarray(frames) / 12
    targets = np.deg2rad(truth + np.array([0.0, cm.RIVAL, -cm.RIVAL]))
    etas = np.deg2rad(np.asarray(tolerances, float))
    rng = np.random.default_rng(cm.seed(*seed_parts))
    R, _, n = idx.shape
    E = len(etas)
    events = {m: np.empty((R, E, 4), bool) for m in ("pivot-sum", "pivot-sum-chi2", "pivot-arcs")}
    crit = {m: np.empty(R) for m in ("pivot-sum", "pivot-arcs", "studentized")}
    s_ref = np.empty((R, E))
    for lo in range(0, R, CHUNK):
        block = idx[lo:lo + CHUNK]
        m = len(block)
        values = np.stack([zd[block[:, slot], origin + f] for slot, f in enumerate(frames)], axis=1)
        theta, q = pk.visit_stats(values)
        boot = rng.integers(n, size=(m, B, 3, n))
        sample = np.take_along_axis(np.broadcast_to(values[:, None], (m, B, 3, n)), boot, axis=3)
        theta_b, q_b = pk.visit_stats(sample)
        p2, pinf = pivots(theta, q, theta_b)
        c2, cinf = kth(p2), kth(pinf)
        z = np.sum(q_b * np.exp(2j * (theta_b - theta[:, None, :])), axis=-1)       # studentized variant
        crit["studentized"][lo:lo + m] = kth((q_b.sum(axis=-1) - np.abs(z)) / 2)
        S = s_targets(theta, q / 4, times, targets, etas)
        for name, cut in (("pivot-sum", c2[:, None]), ("pivot-sum-chi2", CHI2_2_95)):
            kept = S[:, :, 0] <= cut
            up = kept & (S[:, :, 1] > cut)
            low = kept & (S[:, :, 2] > cut)
            events[name][lo:lo + m] = np.stack([kept, up, low, up & low], axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            radii = np.where(q > 0, np.arcsin(np.minimum(1.0, np.sqrt(cinf[:, None] / np.where(q > 0, q, 1.0)))),
                             np.pi / 2)
        for e in range(E):
            events["pivot-arcs"][lo:lo + m, e] = cm.evaluate(theta, radii, frames, truth, np.rad2deg(etas[e]))
        crit["pivot-sum"][lo:lo + m] = c2
        crit["pivot-arcs"][lo:lo + m] = cinf
        s_ref[lo:lo + m] = S[:, :, 0]
    return events, crit, s_ref


def pivot_item(item):
    ai, name, n, origin, middles = item
    tracks = cm.population(name)
    pilot_ids, gold_ids, dest_ids = cm.split(sorted(tracks), FRACTIONS)
    zp = cm.complex_matrix(tracks, pilot_ids, 79)
    zg = cm.complex_matrix(tracks, gold_ids, 79)
    zd = cm.complex_matrix(tracks, dest_ids, 79)
    gold = cm.dense_line(zg, origin)["slope"]
    population = cm.dense_line(zd, origin)
    dense_pilot = Pilot(zp, origin)
    _, _, hist_tol = historical_inputs(name, origin)
    idx = cm.destructive_draws(np.random.default_rng(cm.seed(3, ai, origin, n, 1)), len(dest_ids), TRIALS, n)[:REPLAYS]
    rows = []
    for middle in sorted(set(middles.values())):
        frames = (0, middle, 72)
        tols = {"historical": hist_tol(frames), "dense pilot": dense_pilot.tolerance(frames), "none": 0.0}
        names = list(tols)
        required = cm.required_tolerance(population["angle"], frames, gold)   # m_D(v_ref), degrees
        events, crit, s_ref = pivot_events(zd, idx, origin, middle, gold, [tols[t] for t in names],
                                           (61, ai, origin, n, middle))
        for e, tol_name in enumerate(names):
            for method, ev in events.items():
                row = dict(acquisition=name, origin=origin, n=n, middle_frame=middle,
                           designs=" | ".join(d for d, m in middles.items() if m == middle),
                           tolerance=tol_name, tolerance_deg=float(tols[tol_name]), method=method,
                           replays=len(idx), overlap_threshold_deg=cm.overlap_threshold(frames),
                           gold_slope_deg_h=gold, required_tolerance_deg=required,
                           population_margin_deg=float(tols[tol_name]) - required,
                           median_critical_value=(CHI2_2_95 if method == "pivot-sum-chi2"
                                                  else float(np.median(crit[method]))),
                           median_studentized_critical_value=float(np.median(crit["studentized"])),
                           median_s_reference=float(np.median(s_ref[:, e])))
                row.update({ev_name: float(v) for ev_name, v in zip(cm.EVENTS, ev[:, e].mean(axis=0))})
                rows.append(row)
    return name, n, origin, rows


def items(budgets=(50, 100)):
    plans = plan_middles()
    out = []
    for ai, name in enumerate(cm.ACQUISITIONS):
        pool = len(cm.split(sorted(cm.population(name)), FRACTIONS)[2])
        for n in budgets:
            if 3 * n > pool or (n == 100 and pool < 300):
                continue
            for origin in cm.ORIGINS:
                out.append((ai, name, n, origin, dict(FIXED, **plans[(name, origin, n)])))
    return out


# ----------------------------------------------------------------------------- checks
def selftest():
    rng = np.random.default_rng(11)
    t = np.array([0.0, 1.5, 6.0])
    worst = -np.inf
    for _ in range(4000):
        truth = rng.uniform(-0.5, 0.5)
        eta = rng.uniform(0, 0.4)
        phi0 = rng.uniform(0, np.pi)
        rho = rng.uniform(-eta, eta, 3)                          # population residuals inside the tolerance
        eps = rng.normal(0, rng.uniform(0.01, 0.5), 3)          # sampling errors
        q = rng.uniform(0.1, 50, 3)
        theta = phi0 + truth * t + rho + eps
        S = s_targets(theta[None], (q / 4)[None], t, np.array([truth, 0.0, 0.0]), np.array([eta]))[0, 0, 0]
        P = (q.sum() - abs(np.sum(q * np.exp(2j * eps)))) / 2
        worst = max(worst, S - P)
        if S > P + 1e-9:
            raise AssertionError(f"pivot inequality violated: S={S}, P={P}")
    print(f"pivot inequality S_eta(v) <= P held in 4,000 random cases (largest S - P = {worst:.2e})")
    phis = np.linspace(0, np.pi, 20001, endpoint=False)
    for _ in range(300):
        theta, q = rng.uniform(0, np.pi, 3), rng.uniform(0.5, 30, 3)
        u, eta = rng.uniform(-1, 1), rng.uniform(0, 0.5)
        d = np.abs((theta[None] - phis[:, None] - u * t[None] + np.pi / 2) % np.pi - np.pi / 2)
        brute = np.min(np.sin(np.maximum(d - eta, 0))**2 @ q)
        exact = s_targets(theta[None], (q / 4)[None], t, np.array([u, u, u]), np.array([eta]))[0, 0, 0]
        if exact > brute + 1e-9 or exact < brute - 1e-3 * max(1.0, brute):
            raise AssertionError(f"S_eta mismatch: exact {exact}, phase grid {brute}")
    print("S_eta from the exact profile matches a 20,001-point phase grid in 300 random cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", nargs="?", choices=("resolution", "pivot"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="first items only (timing checks)")
    args = parser.parse_args()
    selftest()
    if args.selftest or args.part is None:
        return
    start = time.time()
    work = items()
    if args.limit:
        work = work[:args.limit]
    rows = []
    func = resolution_item if args.part == "resolution" else pivot_item
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(func, work):
            if args.part == "resolution":
                rows += result
                print(f"{result[0]['acquisition']} n={result[0]['n']} origin {result[0]['origin']} "
                      f"({time.time() - start:.0f} s)", flush=True)
            else:
                name, n, origin, r = result
                rows += r
                print(f"{name} n={n} origin {origin} ({time.time() - start:.0f} s)", flush=True)
    out = RESULTS / ("resolution-condition.csv" if args.part == "resolution" else "pivot-tolerance.csv")
    if args.limit:
        out = out.with_name(out.stem + "-partial.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out.relative_to(PAPER)} ({len(rows)} rows, {time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
