"""Reference-matched slowing factor in the cycle-matched transcriptomic emulation.

    python -I seq-rpe1/slowing_factor.py        # about 45 minutes

A window-averaged readout rotation rate need not change monotonically with progression speed
(time_rescaling.py). A treated arm can instead be compared with a control arm directly: under a
uniform s-fold slowing, the treated cohort at age a is distributed as the control cohort at
age a / s (exact for cycle-matched avatars), so the slowing factor s is estimated by matching
treated snapshot moments to the control trajectory read at a / s.

Design (fixed before any outcome was computed):
  * readout: expression plane, window W1 (visits at 0.5 + t h after division, t in [0, 6] h),
    steady-state mapping, all 5,422 sequenced cells (the main setting of replays.py);
  * control arm: the dense gold-standard avatar cohort (30% of the live tracks, the reference
    of replays.py). Its centred complex second moment m_C(a / s) is computed exactly for s on the
    grid 0.70, 0.71, ..., 2.00 by matching every gold track at cycle coordinate (a / s) / T to its
    five nearest sequenced cells;
  * treated arms: the destructive part (50% of tracks) with every cycle lengthened by s0 in
    {1.0, 1.25, 1.5}; replays use the held-out draws of replays.py (seed sc.seed(5, 0, 0, n),
    2,000 replays, 3n distinct tracks, each matched to the nearest unused sequenced cell, so no
    cell is observed twice); n = 50, 100 and 200 cells per visit. At s0 = 1 the treated arm matches
    the baseline replay, whose Wald outcome for the equal schedule at n = 50 must reproduce
    replays.csv exactly;
  * statistic: per visit k the centred complex second moment y_k of the n cells and its sandwich
    covariance S_k (per-cell covariance of the real and imaginary parts of c^2, divided by n);
  * estimator: Gaussian moment likelihood with a common phase offset phi (a rotation of the
    readout plane between arms),
        Q(s, phi) = sum_k (y_k - e^{2 i phi} m_C(a_k / s))^T S_k^{-1} (y_k - e^{2 i phi} m_C(a_k / s)),
    profiled over phi on a 0.125-degree grid; s_hat = grid argmin of min_phi Q;
  * interval: {s : min_phi Q(s, phi) - min Q <= 3.841} (likelihood ratio, chi-square 1 df, 95%);
  * second interval, added after the chi-square interval was seen to under-cover at s0 = 1 and
    n = 50 (both versions are reported): the same likelihood-ratio set with a bootstrap critical
    value, as for the palbociclib profile-likelihood sets: c* is the ceil(0.95 (B + 1))-th smallest
    of LR*(s_hat) = Q*(s_hat) - min_s Q*(s) over B = 199 resamples of the n treated cells within
    each visit (stream sc.seed(7, n, 100 s0, schedule index)); the control reference is held fixed.
    For speed both data and resamples are profiled over phi by a 5-degree grid in 2 phi refined on
    a 0.25-degree grid within +-5 degrees of its best point;
  * schedules: equal (0, 3, 6 h), shifted (0, 2 h 35, 6 h), the two quarter turns (0, 1.5, 6 h)
    and (0, 4.5, 6 h), and a PPS-style schedule for s: the three visits within the window (at
    least 30 min apart) that maximize the phase-profiled Fisher information about s at s = 1,
    computed from the pilot (20%) avatar cohort only (derivative of its moment trajectory by a
    central difference in s with step 0.05; per-cell sandwich covariance of the pilot);
  * reported: bias, root-mean-square error and median of s_hat, coverage of s0 by the interval,
    frequency of excluding s = 1 (size at s0 = 1, power at s0 = 1.25 and 1.5), estimates at the
    grid boundary, and the median window-averaged readout rate (periodogram of the three visit
    moments, as in replays.py) for contrast.

Output: seq-rpe1/results/slowing-factor.csv and slowing-factor-plan.csv.
"""
import sys
import time
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import numba  # noqa: E402

import avatar_core as ac  # noqa: E402
import seqcommon as sc  # noqa: E402

ORIGIN = sc.WINDOWS["W1"]
S_GRID = np.round(np.arange(0.70, 2.0 + 1e-9, 0.01), 2)
PSI = np.deg2rad(np.arange(0.0, 360.0, 0.25))          # psi = 2 phi; 0.125-degree steps in phi
TRUTHS = (1.0, 1.25, 1.5)
NS = (50, 100, 200)
TRIALS = 2000
LR_CUT = 3.841458820694124
DELTA = 0.05
MIN_GAP = 6
FIXED = {"equal": (0, 36, 72), "shifted": (0, 31, 72), "quarter-early": (0, 18, 72), "quarter-late": (0, 54, 72)}
CHUNK = 20
B = 199
K_INDEX = int(np.ceil(0.95 * (B + 1))) - 1
COARSE_PSI = np.deg2rad(np.arange(0.0, 360.0, 5.0))
FINE_PSI = np.deg2rad(np.arange(-5.0, 5.0 + 1e-9, 0.25))


def slowed(tracks, s):
    out = object.__new__(ac.Tracks)
    out.ids, out.points = tracks.ids, tracks.points
    out.cycle, out.g1, out.frames = tracks.cycle * s, tracks.g1 * s, tracks.frames
    return out


def cohort_moments(tracks, pool, age_h):
    """Moment and per-cell sandwich covariance of the avatar cohort at a (fractional) age."""
    w, _ = pool.knn_weights(age_h / tracks.cycle)
    return sc.moments(pool.values["expression"], w)


def plan_for_s(pilot, pool):
    """PPS-style schedule for s: maximize the phase-profiled Fisher information at s = 1."""
    J = []
    for f in range(sc.WINDOW):
        a = (ORIGIN + f) / sc.FRAMES_PER_HOUR
        here = cohort_moments(pilot, pool, a)
        up = cohort_moments(pilot, pool, a / (1 + DELTA))["moment"]
        down = cohort_moments(pilot, pool, a / (1 - DELTA))["moment"]
        g_s = (up - down) / (2 * DELTA)
        g_phi = 2j * here["moment"]
        G = np.array([[g_s.real, g_phi.real], [g_s.imag, g_phi.imag]])
        J.append(G.T @ np.linalg.inv(here["cov"]) @ G)
    J = np.array(J)
    best, rows = None, []
    for triple in combinations(range(sc.WINDOW), 3):
        if min(np.diff(triple)) < MIN_GAP:
            continue
        M = J[list(triple)].sum(axis=0)
        info = M[0, 0] - M[0, 1] ** 2 / M[1, 1]
        if best is None or info > best[0] + 1e-12:
            best = (info, triple)
    for name, frames in dict(FIXED, **{"PPS for s": best[1]}).items():
        M = J[list(frames)].sum(axis=0)
        rows.append(dict(schedule=name, frames=" ".join(map(str, frames)),
                         profiled_info_per_cell=float(M[0, 0] - M[0, 1] ** 2 / M[1, 1])))
    return best[1], rows


def treated_values(tracks, pool, frames, idx):
    """Expression values (trials, 3, n) of the matched avatars, exactly as replays.replay_setting."""
    trials, _, n = idx.shape
    k = ac.kappa()
    targets = [tracks.coordinate(ORIGIN + f, "era", k)[idx[:, slot, :]] for slot, f in enumerate(frames)]
    targets = np.concatenate(targets, axis=1)
    match = ac.greedy_match(pool.coordinate, np.ascontiguousarray(targets))
    if np.any([len(np.unique(row)) != 3 * n for row in match[:50]]):
        raise RuntimeError("a sequenced cell was reused within a replay")
    return pool.values["expression"][match].reshape(trials, 3, n)


def snapshot_stats(values):
    """Centred complex second moments (trials, K) and their sandwich covariances (trials, K, 2, 2)."""
    c = values - values.mean(axis=-1, keepdims=True)
    c2 = c ** 2
    y = c2.mean(axis=-1)
    dev = c2 - y[..., None]
    n = values.shape[-1]
    parts = np.stack([dev.real, dev.imag], axis=-1)                       # (trials, K, n, 2)
    cov = np.einsum("...nj,...ni->...ji", parts, parts) / n / n            # per-cell covariance / n
    return y, cov


def profile_q(y, cov, control):
    """min over phi of Q(s, phi) for every replay and grid value of s: (trials, S)."""
    W = np.linalg.inv(cov)                                                 # (trials, K, 2, 2)
    a, b, c = W[..., 0, 0], W[..., 0, 1], W[..., 1, 1]
    yv = np.stack([y.real, y.imag], axis=-1)
    yWy = np.einsum("tki,tkij,tkj->t", yv, W, yv)
    u = np.einsum("tkij,tkj->tki", W, yv)
    u = u[..., 0] + 1j * u[..., 1]                                         # (trials, K)
    beta = (a - c) / 2 - 1j * b
    x = control                                                            # (S, K)
    C0 = yWy[:, None] + np.einsum("tk,sk->ts", (a + c) / 2, np.abs(x) ** 2)
    A1 = -2 * np.einsum("tk,sk->ts", np.conj(u), x)
    A2 = np.einsum("tk,sk->ts", beta, x ** 2)
    e1, e2 = np.exp(1j * PSI), np.exp(2j * PSI)
    out = np.empty(C0.shape)
    for lo in range(0, len(C0), CHUNK):
        sl = slice(lo, lo + CHUNK)
        q = (C0[sl, :, None] + (A1[sl, :, None] * e1[None, None, :]).real
             + (A2[sl, :, None] * e2[None, None, :]).real)
        out[sl] = q.min(axis=2)
    return out


def coefficients(y, cov, control):
    """C0, A1, A2 of Q(s, psi) = C0 + Re(A1 e^{i psi}) + Re(A2 e^{2 i psi}); leading shape (..., S)."""
    W = np.linalg.inv(cov)
    a, b, c = W[..., 0, 0], W[..., 0, 1], W[..., 1, 1]
    yv = np.stack([y.real, y.imag], axis=-1)
    yWy = np.einsum("...ki,...kij,...kj->...", yv, W, yv)
    u = np.einsum("...kij,...kj->...ki", W, yv)
    u = u[..., 0] + 1j * u[..., 1]
    beta = (a - c) / 2 - 1j * b
    C0 = yWy[..., None] + np.einsum("...k,sk->...s", (a + c) / 2, np.abs(control) ** 2)
    A1 = -2 * np.einsum("...k,sk->...s", np.conj(u), control)
    A2 = np.einsum("...k,sk->...s", beta, control ** 2)
    return C0, A1, A2


@numba.njit(cache=True)
def min_over_psi(C0, A1, A2, coarse, fine):
    """min over psi of C0 + Re(A1 e^{i psi}) + Re(A2 e^{2 i psi}) (coarse grid, then local fine grid)."""
    flat_c = np.ascontiguousarray(C0).ravel()
    flat_1 = np.ascontiguousarray(A1).ravel()
    flat_2 = np.ascontiguousarray(A2).ravel()
    flat_o = np.empty(flat_c.shape[0])
    c1, s1, c2, s2 = np.cos(coarse), np.sin(coarse), np.cos(2 * coarse), np.sin(2 * coarse)
    f1, g1, f2, g2 = np.cos(fine), np.sin(fine), np.cos(2 * fine), np.sin(2 * fine)
    for i in range(flat_c.shape[0]):
        c0 = flat_c[i]
        ar, ai = flat_1[i].real, flat_1[i].imag
        br, bi = flat_2[i].real, flat_2[i].imag
        best, j_best = 1e300, 0
        for j in range(coarse.shape[0]):
            q = c0 + ar * c1[j] - ai * s1[j] + br * c2[j] - bi * s2[j]
            if q < best:
                best, j_best = q, j
        cb, sb, cb2, sb2 = c1[j_best], s1[j_best], c2[j_best], s2[j_best]
        for j in range(fine.shape[0]):
            cp = cb * f1[j] - sb * g1[j]
            sp = sb * f1[j] + cb * g1[j]
            cp2 = cb2 * f2[j] - sb2 * g2[j]
            sp2 = sb2 * f2[j] + cb2 * g2[j]
            q = c0 + ar * cp - ai * sp + br * cp2 - bi * sp2
            if q < best:
                best = q
        flat_o[i] = best
    return flat_o.reshape(C0.shape)


def bootstrap_sets(values, control, rng):
    """Bootstrap-calibrated likelihood-ratio sets: LR (trials, S) and c* (trials,)."""
    trials, K, n = values.shape
    lr = np.empty((trials, len(S_GRID)))
    crit = np.empty(trials)
    for lo in range(0, trials, CHUNK):
        v = values[lo:lo + CHUNK]
        m = len(v)
        y, cov = snapshot_stats(v)
        prof = min_over_psi(*coefficients(y, cov, control), COARSE_PSI, FINE_PSI)
        lr[lo:lo + m] = prof - prof.min(axis=1, keepdims=True)
        hat = np.argmin(prof, axis=1)
        idx = rng.integers(n, size=(m, B, K, n))
        sample = np.take_along_axis(np.broadcast_to(v[:, None], (m, B, K, n)), idx, axis=3)
        yb, covb = snapshot_stats(sample)
        profb = min_over_psi(*coefficients(yb, covb, control), COARSE_PSI, FINE_PSI)
        stat = profb[np.arange(m)[:, None], np.arange(B)[None, :], hat[:, None]]
        stat = np.sort(stat - profb.min(axis=2), axis=1)
        crit[lo:lo + m] = stat[:, K_INDEX]
    return lr, crit


def main():
    start = time.time()
    dest = sc.dest()
    parts = ac.load_tracks()
    pool = ac.Pool("era", "all")
    gold = parts["gold"].subset(parts["gold"].frames >= ORIGIN + sc.WINDOW)
    pilot = parts["pilot"].subset(parts["pilot"].frames >= ORIGIN + sc.WINDOW)
    tracks = parts["destructive"].subset(parts["destructive"].frames >= ORIGIN + sc.WINDOW)
    pps_frames, plan_rows = plan_for_s(pilot, pool)
    schedules = dict(FIXED, **{"PPS for s": pps_frames})
    print(f"PPS schedule for s: frames {pps_frames} ({time.time() - start:.0f} s)", flush=True)
    frames_needed = sorted({f for fr in schedules.values() for f in fr})
    control = {f: np.array([cohort_moments(gold, pool, (ORIGIN + f) / sc.FRAMES_PER_HOUR / s)["moment"]
                            for s in S_GRID]) for f in frames_needed}
    print(f"control trajectory ready ({time.time() - start:.0f} s)", flush=True)

    # reproduction of the published replay at s0 = 1 (equal schedule, n = 50, no tolerance)
    published = pd.read_csv(sc.RESULTS / "replays.csv")
    ref = published[(published.mapping == "era") & (published["pool"] == "all") & (published.window == "W1")
                    & (published.plane == "expression") & (published.schedule == "equal") & (published.n == 50)
                    & (published.tolerance == "none")].iloc[0]
    rng = np.random.default_rng(sc.seed(5, 0, 0, 50))
    idx = dest.destructive_draws(rng, len(tracks.ids), TRIALS, 50)
    values = treated_values(tracks, pool, FIXED["equal"], idx)
    arcs = [dest.wald_arcs(values[:, slot, :]) for slot in range(3)]
    ev = dest.evaluate(np.column_stack([x[0] for x in arcs]), np.column_stack([x[1] for x in arcs]),
                       FIXED["equal"], ref.gold_rate_deg_h, 0.0).sum(axis=0)
    if list(ev) != [ref.obs_kept, ref.obs_kept_excl_up, ref.obs_kept_excl_lo, ref.obs_kept_excl_both]:
        raise SystemExit(f"published replay not reproduced: {ev}")
    print("published expression-plane replay (equal, n = 50) reproduced exactly", flush=True)

    rows = []
    i_one = int(np.flatnonzero(S_GRID == 1.0)[0])
    for n in NS:
        rng = np.random.default_rng(sc.seed(5, 0, 0, n))
        idx = dest.destructive_draws(rng, len(tracks.ids), TRIALS, n)
        for s0 in TRUTHS:
            treated = slowed(tracks, s0)
            i_true = int(np.flatnonzero(S_GRID == s0)[0])
            for s_index, (name, frames) in enumerate(schedules.items()):
                values = treated_values(treated, pool, frames, idx)
                y, cov = snapshot_stats(values)
                x = np.column_stack([control[f] for f in frames])
                prof = profile_q(y, cov, x)
                lr = prof - prof.min(axis=1, keepdims=True)
                s_hat = S_GRID[np.argmin(prof, axis=1)]
                rate = dest.periodogram_rate(y, frames)
                width = np.array([S_GRID[r <= LR_CUT].max() - S_GRID[r <= LR_CUT].min() for r in lr])
                lr_b, crit = bootstrap_sets(values, x, np.random.default_rng(sc.seed(7, n, round(100 * s0), s_index)))
                inside = lr_b <= crit[:, None]
                width_b = np.array([S_GRID[r].max() - S_GRID[r].min() for r in inside])
                rows.append(dict(n=n, true_s=s0, schedule=name, frames=" ".join(map(str, frames)), replays=TRIALS,
                                 median_s_hat=float(np.median(s_hat)), bias=float(np.mean(s_hat) - s0),
                                 rmse=float(np.sqrt(np.mean((s_hat - s0) ** 2))),
                                 coverage=float(np.mean(lr[:, i_true] <= LR_CUT)),
                                 excludes_one=float(np.mean(lr[:, i_one] > LR_CUT)),
                                 covers_and_excludes_one=float(np.mean((lr[:, i_true] <= LR_CUT) & (lr[:, i_one] > LR_CUT))),
                                 at_boundary=float(np.mean((s_hat == S_GRID[0]) | (s_hat == S_GRID[-1]))),
                                 median_interval_span=float(np.median(width)),
                                 boot_coverage=float(np.mean(inside[:, i_true])),
                                 boot_excludes_one=float(np.mean(~inside[:, i_one])),
                                 boot_covers_and_excludes_one=float(np.mean(inside[:, i_true] & ~inside[:, i_one])),
                                 boot_median_critical_value=float(np.median(crit)),
                                 boot_median_interval_span=float(np.median(width_b)),
                                 median_readout_rate_deg_h=float(np.median(rate))))
                print(f"n={n} s0={s0} {name:14s} median {rows[-1]['median_s_hat']:.2f} rmse {rows[-1]['rmse']:.3f} "
                      f"cover {rows[-1]['coverage']:.3f} excl1 {rows[-1]['excludes_one']:.3f} "
                      f"boot cover {rows[-1]['boot_coverage']:.3f} excl1 {rows[-1]['boot_excludes_one']:.3f} "
                      f"rate {rows[-1]['median_readout_rate_deg_h']:.1f} ({time.time() - start:.0f} s)", flush=True)
    sc.write_csv(sc.RESULTS / "slowing-factor.csv", rows)
    sc.write_csv(sc.RESULTS / "slowing-factor-plan.csv", plan_rows)


if __name__ == "__main__":
    main()
