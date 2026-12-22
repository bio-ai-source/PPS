"""Tolerance-aware phase-profiled likelihood: exact profile over the phase (numba kernels).

For visit axis estimates theta_k (radians), weights w_k = q_k / 4 and visit times t_k (hours),
the tolerance-aware profile of a candidate rate u (rad/h) is

    M_eta(u) = max_phi sum_k w_k cos(2 [d_pi(theta_k - phi - u t_k) - eta]_+),

where d_pi is the distance to the nearest multiple of pi. With doubled angles a_k = 2 theta_k -
2 u t_k and psi = 2 phi, each term is w_k cos([|a_k - psi| - 2 eta]_+) (distance on the circle),
which equals the largest value of w_k cos(a_k - b_k - psi) over per-visit rotations |b_k| <= 2 eta.
On the circle the summand is a constant (inside the tolerance) or a cosine centred at
a_k +- 2 eta, with breakpoints at a_k - 2 eta, a_k + 2 eta and a_k + pi. Between consecutive
breakpoints the sum is C + Re(Z e^{-i psi}); its maximum over the circle is attained at a
stationary point inside one of these pieces (the breakpoints a_k +- 2 eta are smooth joins and
a_k + pi is a convex corner), so M_eta(u) is computed exactly as the largest C + |Z| over the
pieces that contain arg Z. For eta = 0 this reduces to |sum_k w_k e^{i a_k}| = |X(u)|.

The maximum over a rate grid uses exact branch and bound: M_eta is Lipschitz in u with constant
L = sum_k 2 w_k t_k, so a cell is skipped only when its Lipschitz upper bound lies below the
running maximum; the result equals the maximum over every grid point (verified against
exhaustive evaluation in plr_tolerance.py --selftest).
"""
import math

import numba
import numpy as np

TWO_PI = 2 * math.pi
COARSE = 16


@numba.njit(cache=True)
def profile_eta(th2, cth, sth, w, t2, u, cu, su, eta2, ce, se, ws):
    """M_eta(u).

    th2: doubled axis angles 2 theta_k; cth, sth: their cosines and sines; t2 = 2 t_k;
    cu, su: cos and sin of -u t2_k; eta2 = 2 eta with ce, se its cosine and sine;
    ws: float scratch of length >= 12 K (angles, unit vectors, keys)."""
    K = th2.shape[0]
    zr = 0.0
    zi = 0.0
    for k in range(K):
        er = cth[k] * cu[k] - sth[k] * su[k]
        ei = cth[k] * su[k] + sth[k] * cu[k]
        ws[k] = er
        ws[K + k] = ei
        zr += w[k] * er
        zi += w[k] * ei
    if eta2 <= 0.0:
        return math.hypot(zr, zi)
    total = 0.0
    for k in range(K):
        total += w[k]
    if eta2 >= math.pi:
        return total
    m = 3 * K
    # breakpoint angles (offset 2K), vectors (re at 5K, im at 8K), owner*3+type keys (11K .. 14K)
    for k in range(K):
        a = (th2[k] - u * t2[k]) % TWO_PI
        x0 = a - eta2
        if x0 < 0.0:
            x0 += TWO_PI
        x1 = a + eta2
        if x1 >= TWO_PI:
            x1 -= TWO_PI
        x2 = a + math.pi
        if x2 >= TWO_PI:
            x2 -= TWO_PI
        ws[2 * K + 3 * k] = x0
        ws[2 * K + 3 * k + 1] = x1
        ws[2 * K + 3 * k + 2] = x2
        ws[11 * K + 3 * k] = 3 * k
        ws[11 * K + 3 * k + 1] = 3 * k + 1
        ws[11 * K + 3 * k + 2] = 3 * k + 2
    for i in range(1, m):                       # insertion sort of (angle, key)
        x = ws[2 * K + i]
        key = ws[11 * K + i]
        j = i - 1
        while j >= 0 and ws[2 * K + j] > x:
            ws[2 * K + j + 1] = ws[2 * K + j]
            ws[11 * K + j + 1] = ws[11 * K + j]
            j -= 1
        ws[2 * K + j + 1] = x
        ws[11 * K + j + 1] = key
    for i in range(m):                          # unit vectors of sorted breakpoints
        key = int(ws[11 * K + i])
        k = key // 3
        typ = key - 3 * k
        er = ws[k]
        ei = ws[K + k]
        if typ == 0:
            ws[5 * K + i] = er * ce + ei * se
            ws[8 * K + i] = ei * ce - er * se
        elif typ == 1:
            ws[5 * K + i] = er * ce - ei * se
            ws[8 * K + i] = ei * ce + er * se
        else:
            ws[5 * K + i] = -er
            ws[8 * K + i] = -ei
    # state of every visit on the first piece [bp_0, bp_1]
    lo0 = ws[2 * K]
    hi0 = ws[2 * K + 1] if m > 1 else lo0 + TWO_PI
    mid = 0.5 * (lo0 + hi0)
    c = 0.0
    zr = 0.0
    zi = 0.0
    for k in range(K):
        a = (th2[k] - u * t2[k]) % TWO_PI
        d = (mid - a + math.pi) % TWO_PI - math.pi
        er = ws[k]
        ei = ws[K + k]
        if abs(d) <= eta2:
            c += w[k]
        elif d > 0:
            zr += w[k] * (er * ce - ei * se)
            zi += w[k] * (ei * ce + er * se)
        else:
            zr += w[k] * (er * ce + ei * se)
            zi += w[k] * (ei * ce - er * se)
    best = -1e300
    for j in range(m):
        if j > 0:                               # cross breakpoint j: update the owner's regime
            key = int(ws[11 * K + j])
            k = key // 3
            typ = key - 3 * k
            er = ws[k]
            ei = ws[K + k]
            if typ == 0:                        # leaves cos(- side), enters tolerance
                zr -= w[k] * (er * ce + ei * se)
                zi -= w[k] * (ei * ce - er * se)
                c += w[k]
            elif typ == 1:                      # leaves tolerance, enters cos(+ side)
                c -= w[k]
                zr += w[k] * (er * ce - ei * se)
                zi += w[k] * (ei * ce + er * se)
            else:                               # crosses the antipode: + side -> - side
                zr -= w[k] * (er * ce - ei * se)
                zi -= w[k] * (ei * ce + er * se)
                zr += w[k] * (er * ce + ei * se)
                zi += w[k] * (ei * ce - er * se)
        lo = ws[2 * K + j]
        hi = ws[2 * K + j + 1] if j + 1 < m else ws[2 * K] + TWO_PI
        length = hi - lo
        if length <= 1e-15:
            continue
        r = math.hypot(zr, zi)
        if r <= 1e-300:
            cand = c
        else:
            lr = ws[5 * K + j]
            li = ws[8 * K + j]
            jn = j + 1 if j + 1 < m else 0
            hr = ws[5 * K + jn]
            hi_i = ws[8 * K + jn]
            tol = 1e-12 * r
            c1 = lr * zi - li * zr              # cross(lo, Z) >= 0: Z is ccw of lo
            c2 = zr * hi_i - zi * hr            # cross(Z, hi) >= 0: hi is ccw of Z
            if length <= math.pi:                # inside: ccw of lo, cw of hi, same side as the bisector
                inside = c1 >= -tol and c2 >= -tol and (lr + hr) * zr + (li + hi_i) * zi >= -tol
            else:
                inside = not (c1 < -tol and c2 < -tol)
            if inside:
                cand = c + r
            else:
                continue
        if cand > best:
            best = cand
    return best


@numba.njit(cache=True)
def _eval(th2, cth, sth, w, t2, u, eta2, ce, se, ws, cu, su):
    for k in range(t2.shape[0]):
        cu[k] = math.cos(-u * t2[k])
        su[k] = math.sin(-u * t2[k])
    return profile_eta(th2, cth, sth, w, t2, u, cu, su, eta2, ce, se, ws)


@numba.njit(cache=True)
def grid_max(th2, cth, sth, w, t2, grid, gc, gs, eta2, ce, se, ws, values, done, stack):
    """Exact maximum of M_eta over the grid (hierarchical branch and bound).

    gc, gs: (G, K) cos and sin of -grid_i t2_k. Fills values/done for evaluated points.
    Returns (maximum, number of evaluations)."""
    G = grid.shape[0]
    for i in range(G):
        done[i] = False
    lip = 0.0
    for k in range(t2.shape[0]):
        lip += w[k] * abs(t2[k])
    step = grid[1] - grid[0]
    best = -1e300
    evals = 0
    i = 0
    while True:
        values[i] = profile_eta(th2, cth, sth, w, t2, grid[i], gc[i], gs[i], eta2, ce, se, ws)
        done[i] = True
        evals += 1
        if values[i] > best:
            best = values[i]
        if i == G - 1:
            break
        i = min(i + COARSE, G - 1)
    top = 0
    a = 0
    while a < G - 1:
        b = min(a + COARSE, G - 1)
        stack[top, 0] = a
        stack[top, 1] = b
        top += 1
        a = b
    while top > 0:
        top -= 1
        a = stack[top, 0]
        b = stack[top, 1]
        if b - a <= 1:
            continue
        bound = 0.5 * (values[a] + values[b]) + lip * 0.5 * (b - a) * step
        if bound < best - 1e-9 * abs(best) - 1e-12:
            continue
        mid = (a + b) // 2
        values[mid] = profile_eta(th2, cth, sth, w, t2, grid[mid], gc[mid], gs[mid], eta2, ce, se, ws)
        done[mid] = True
        evals += 1
        if values[mid] > best:
            best = values[mid]
        stack[top, 0] = a
        stack[top, 1] = mid
        top += 1
        stack[top, 0] = mid
        stack[top, 1] = b
        top += 1
    return best, evals


@numba.njit(cache=True)
def plr_replays(theta, w, boot_theta, boot_w, times, grid, targets, etas, k_index):
    """Tolerance-aware PLR sets for many replays (angles in radians, rates in rad/h, times in h).

    theta, w: (R, K) data axis angles and weights q_k / 4; boot_theta, boot_w: (R, B, K) from
    within-visit bootstrap resamples; targets: (3,) rates at which T is evaluated (reference,
    +rival, -rival); etas: (E,) declared tolerances. Returns T (R, E, 3), c* (R, E) and the
    estimate's grid index (R, E).

    Estimate: grid argmax of M_eta; ties (a tolerance plateau, within a relative 1e-9) are broken
    by the larger tolerance-free profile |X(u)|, then by the smaller rate. Critical value: the
    k_index-th smallest (0-based) of T*(v_hat) = 2 {max_u M*_eta(u) - M*_eta(v_hat)} over the B
    resamples.
    """
    R, K = theta.shape
    B = boot_theta.shape[1]
    E = etas.shape[0]
    G = grid.shape[0]
    t2 = 2.0 * times
    gc = np.empty((G, K))
    gs = np.empty((G, K))
    for i in range(G):
        for k in range(K):
            gc[i, k] = math.cos(-grid[i] * t2[k])
            gs[i, k] = math.sin(-grid[i] * t2[k])
    T = np.empty((R, E, 3))
    crit = np.empty((R, E))
    est = np.empty((R, E), np.int64)
    values = np.empty(G)
    done = np.empty(G, np.bool_)
    stack = np.empty((2 * G + 64, 2), np.int64)
    ws = np.empty(14 * K)
    cu = np.empty(K)
    su = np.empty(K)
    tb = np.empty(B)
    th2 = np.empty(K)
    cth = np.empty(K)
    sth = np.empty(K)
    bth2 = np.empty(K)
    bc = np.empty(K)
    bs = np.empty(K)
    for r in range(R):
        ww = w[r]
        for k in range(K):
            th2[k] = 2.0 * theta[r, k]
            cth[k] = math.cos(th2[k])
            sth[k] = math.sin(th2[k])
        for e in range(E):
            eta2 = 2.0 * etas[e]
            ce = math.cos(eta2)
            se = math.sin(eta2)
            top, _ = grid_max(th2, cth, sth, ww, t2, grid, gc, gs, eta2, ce, se, ws, values, done, stack)
            thresh = top - 1e-9 * abs(top) - 1e-12
            best_i = -1
            best_m0 = -1e300
            for i in range(G):
                if done[i] and values[i] >= thresh:
                    m0 = profile_eta(th2, cth, sth, ww, t2, grid[i], gc[i], gs[i], 0.0, ce, se, ws)
                    if m0 > best_m0 + 1e-12:
                        best_m0 = m0
                        best_i = i
            est[r, e] = best_i
            for j in range(3):
                T[r, e, j] = 2.0 * (top - _eval(th2, cth, sth, ww, t2, targets[j], eta2, ce, se, ws, cu, su))
            for b in range(B):
                bw = boot_w[r, b]
                for k in range(K):
                    bth2[k] = 2.0 * boot_theta[r, b, k]
                    bc[k] = math.cos(bth2[k])
                    bs[k] = math.sin(bth2[k])
                top_b, _ = grid_max(bth2, bc, bs, bw, t2, grid, gc, gs, eta2, ce, se, ws, values, done, stack)
                at_hat = profile_eta(bth2, bc, bs, bw, t2, grid[best_i], gc[best_i], gs[best_i], eta2, ce, se, ws)
                tb[b] = 2.0 * (top_b - at_hat)
            tb.sort()
            crit[r, e] = tb[k_index]
    return T, crit, est


@numba.njit(cache=True)
def profile_at(theta, w, times, u, eta):
    """M_eta(u) for one set of visits (convenience; angles in radians)."""
    K = theta.shape[0]
    th2 = 2.0 * theta
    cth = np.cos(th2)
    sth = np.sin(th2)
    ws = np.empty(14 * K)
    cu = np.empty(K)
    su = np.empty(K)
    eta2 = 2.0 * eta
    return _eval(th2, cth, sth, w, 2.0 * times, u, eta2, math.cos(eta2), math.sin(eta2), ws, cu, su)


def visit_stats(values):
    """Axis angle (rad) and sandwich angular information of n cells; values (..., n) complex.

    Identical to drug-robustness/plr_bootstrap.py (robust to radial kurtosis)."""
    c = values - values.mean(axis=-1, keepdims=True)
    sq = c**2
    m = sq.mean(axis=-1)
    orth = np.imag(sq * np.exp(-1j * np.angle(m))[..., None])
    var = orth.var(axis=-1, ddof=1)
    n = values.shape[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(var > 0, n * 4 * np.abs(m)**2 / var, 0.0)
    return np.angle(m) / 2, np.nan_to_num(q)
