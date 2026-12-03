"""Check the PPS numerical routines against independent optimizers.

Run with python verify_pps.py. Requires the same NumPy and SciPy packages
as pps.py. Uses deterministic problems and fixed pseudorandom inputs.
"""
from itertools import product

import numpy as np
from numpy.testing import assert_allclose
from scipy.optimize import linprog, minimize_scalar
from scipy.stats import t as student_t

from pps import (amplitude_fit, design_bounds, exclusion_cap, gaussian_rate_set, length_lower_bound,
                 pair_certificate, paired_divergence, risk_lower_bound, sample_matrices, separation, tv_bound)


PERIOD = np.pi / 2


def covariance(angle, radius, scale=1.0):
    """Covariance scale*I + radius*Q(angle)."""
    cosine = np.cos(2 * angle)
    sine = np.sin(2 * angle)
    return np.array([[scale + radius*cosine, radius*sine],
                     [radius*sine, scale - radius*cosine]])


def test_separation():
    times = np.array([0.17, 1.64, 0.17, 0.71])
    counts = np.array([23, 11, 47, 32])
    radii = np.array([0.07, 0.48, 0.15, 0.0])
    gaps = np.array([-4.4, -0.9, 0.0, 0.08, 0.9, 6.2])
    result, information = separation(gaps, times, counts, radii, 1.0)
    baseline = np.array([covariance(0.33, r) for r in radii])
    for h, expected in zip(gaps, result):
        def twice_kl(shift):
            alternative = np.array([covariance(0.33 + shift + h*t, r)
                                    for t, r in zip(times, radii)])
            tr = np.trace(np.linalg.solve(alternative, baseline), axis1=1, axis2=2)
            det = np.linalg.slogdet(alternative)[1] - np.linalg.slogdet(baseline)[1]
            return counts @ (tr + det - 2)
        x = np.linspace(0, np.pi, 129)
        j = np.argmin([twice_kl(b) for b in x])
        step = x[1] - x[0]
        local = minimize_scalar(twice_kl, bounds=(x[j]-step, x[j]+step),
                                method='bounded')
        assert_allclose(expected, local.fun, atol=1e-9, rtol=1e-9)

    small = 1e-6
    curvature = separation(small, times, counts, radii, 1.0)[0] / small**2
    assert_allclose(curvature, information, rtol=1e-9)
    for scale in [1.e-160, 1.e155]:
        scaled, info = separation(gaps, times, counts, radii*scale, scale)
        assert_allclose(scaled, result, atol=1e-12, rtol=1e-12)
        assert_allclose(info, information, rtol=1e-12)
    for t, r in [(times, radii*0), (times*0, radii), (times, [0, 0.4, 0, 0])]:
        values, info = separation(gaps, t, counts, r, 1)
        assert_allclose(values, 0, atol=1e-12)
        assert_allclose(info, 0, atol=1e-12)
    alias = separation(np.pi / 0.5, [0.3, 0.8, 1.3], [30]*3, [0.22]*3, 1)[0]
    assert alias < 1e-22


def test_design_bounds():
    # Exact equal-weight, two-time result on the first half lobe.
    counts = [37,37]
    radii = np.array([0.375,0.375])
    times = np.array([0.25,1.0])
    domain = (-0.5,0.625)
    diameter = domain[1] - domain[0]
    lag = times[1] - times[0]
    q = 4*counts[0]*radii[0]**2/(1-radii[0]**2)
    exact = q*lag**2/2*np.sinc(diameter*lag/(2*np.pi))**2
    limits = design_bounds(times,counts,radii,1.,domain,intervals=257)
    assert limits[0] <= exact + 1e-12
    assert_allclose(limits[1], exact, rtol=1e-12)

    for shifted_times, shifted_domain, r_new, variance in [
            (times+2**20, domain, radii, 1.),
            (times, (200,200+diameter), radii, 1.),
            (times, domain, radii*1e-160, 1e-160),
            (times, domain, radii*1e155, 1e155)]:
        shifted = design_bounds(shifted_times,counts,r_new,variance,
                                shifted_domain,intervals=257)
        assert_allclose(limits, shifted, atol=1e-9, rtol=1e-11)

    for t,r in [([0,0],radii), (times,[0,0]), (times,[0.0,0.5])]:
        assert_allclose(design_bounds(t,counts,r,1.,domain,intervals=7), [0.,0.],
                        atol=1e-20, rtol=0)
    for d in [np.pi/lag, 1.7*np.pi/lag]:
        lo, hi = design_bounds(times,counts,radii,1.,(0,d),intervals=149)
        assert abs(lo) <= 1e-14 and hi >= 0
        if d == np.pi/lag:
            assert hi < 1e-25

    # Check the published design table. Compare its enclosure to a separately
    # evaluated sum of squared sines, tightened by scalar minimization near
    # each grid minimum. This search checks the example; the proof provides
    # the global lower certificate.
    from csv import DictReader
    from pathlib import Path
    schedules = {'near_alias': [0.,1.,1.01], 'nonuniform': [0.,0.29,0.73]}
    csv_path = Path(__file__).resolve().parent/'example-outputs'/'schedule-design.csv'
    with csv_path.open(newline='') as stream:
        rows = list(DictReader(stream))
    assert {row['schedule'] for row in rows} == set(schedules)
    for row in rows:
        times = np.array(schedules[row['schedule']])
        radii = .2*np.exp(-2*times)
        counts = np.full(3,8000)
        q = 4*counts*radii**2/(1-radii**2)
        information = np.dot(q,(times - (q @ times)/sum(q))**2)
        def profile_per_squared_gap(h):
            h = np.asarray(h)
            phase = h[...,None]*times
            phase_offset = np.angle(np.exp(2j*phase) @ q)/2
            profile = np.sin(phase-phase_offset[...,None])**2 @ q
            result = np.full_like(h, information, dtype=float)
            return np.divide(profile,h**2,out=result,where=(h != 0))
        grid = np.linspace(0,2*np.pi,4097)
        scores = profile_per_squared_gap(grid)
        local = np.where((scores[1:-1] <= scores[:-2]) &
                         (scores[1:-1] <= scores[2:]))[0]+1
        ref = min([scores.min()] + [minimize_scalar(profile_per_squared_gap,
                  bounds=(grid[j-1],grid[j+1]),method='bounded').fun for j in local])
        bounds = design_bounds(times,counts,radii,1.,(-np.pi,np.pi))
        assert bounds[0] <= ref + 1e-11 and ref <= bounds[1] + 1e-11
        assert_allclose([float(row['kappa_lower']),float(row['kappa_upper'])],
                        bounds, rtol=1e-10, atol=1e-12)
        assert_allclose(float(row['effective_information']),information,rtol=1e-11)
        rival_kl = np.pi**2 * profile_per_squared_gap(np.pi) / 2
        assert_allclose(float(row['min_KL_to_rival']), rival_kl, rtol=1e-11)


def minimized_phase_loss(rate, times, counts, moments):
    # Independent oracle: find every local minimum on a fine phase mesh
    # and refine its position with a bounded scalar optimizer.
    def loss(angles):
        angles = np.asarray(angles)
        rays = np.exp(2j * (angles[..., None] + rate * times))
        projections = np.maximum(0, (moments * rays.conjugate()).real)
        return abs(moments - projections * rays)**2 @ counts
    grid = np.linspace(0, np.pi, 2048, endpoint=False)
    vals = loss(grid)
    if np.ptp(vals) < 1e-14:
        return vals.min()
    indices = np.flatnonzero((vals <= np.roll(vals, 1)) & (vals <= np.roll(vals, -1)))
    step = grid[1] - grid[0]
    results = [minimize_scalar(loss, bounds=(grid[i]-step, grid[i]+step),
                               method='bounded', options={'xatol':1e-12}).fun
               for i in indices]
    return min(results)


def test_amplitude_profile():
    t = np.array([0.8, 0.8, 2.1, 1.44, 4.02])
    n = np.array([16, 9, 23, 15, 30])
    angles = np.array([np.pi/2, np.pi/2+0.15, 0.27, -1.21, -0.73])
    radii = np.array([0.45, 0.0, 0.25, 0.1, 0.6])
    mats = [covariance(axis, r) for axis,r in zip(angles, radii)]
    z = radii * np.exp(2j*angles)
    domain = (-2.3, 3.0)
    grid_size = 18
    result = amplitude_fit(t, n, mats, domain, grid_size=grid_size)
    ref = min(minimized_phase_loss(rate,t,n,z) for rate in np.linspace(*domain, grid_size))
    assert_allclose(result.objective, ref, atol=4e-10)
    assert np.all(result.amplitudes >= 0)
    estimate = result.amplitudes * np.exp(2j*(result.phase+result.rate*t))
    assert_allclose(n @ abs(z-estimate)**2, result.objective, atol=1e-11)
    dense_min = min(minimized_phase_loss(rate,t,n,z) for rate in np.linspace(*domain, 109))
    assert result.objective - dense_min <= result.excess_bound + 1e-12
    flat = amplitude_fit(t, n, [np.eye(2)]*len(t), domain, grid_size=5)
    assert_allclose([flat.objective, flat.excess_bound], 0)
    assert_allclose(flat.amplitudes, 0)


def projected_lp(times, axes, widths, domain, phase):
    # Fix the absolute phase in one angular chart, enumerate unrestricted
    # orthogonal-axis lifts, and minimize/maximize the rate via linear programming.
    phase_bounds = (0, PERIOD) if phase is None else (phase % PERIOD, phase % PERIOD)
    rates = domain
    choices, retained = [], []
    for t,a,w in zip(times, axes, widths):
        if w is None:
            continue
        low = phase_bounds[0] + min(t*rates[0], t*rates[1])
        high = phase_bounds[1] + max(t*rates[0], t*rates[1])
        choices.append(range(int(np.floor((low-a-w)/PERIOD)),
                             int(np.ceil((high-a+w)/PERIOD))+1))
        retained.append((t,a,w))
    rows = np.array([[1, t] for t,_,_ in retained])
    if not retained:
        return [domain]
    bounds = [phase_bounds, rates]
    found = []
    for lifts in product(*choices):
        centers = np.array([a+j*PERIOD for (_,a,_),j in zip(retained,lifts)])
        widths_np = np.array([w for _,_,w in retained])
        rhs = np.r_[centers+widths_np, -centers+widths_np]
        lhs = np.vstack((rows, -rows))
        minimum = linprog([0,1], A_ub=lhs, b_ub=rhs, bounds=bounds, method='highs')
        if minimum.success:
            maximum = linprog([0,-1], A_ub=lhs, b_ub=rhs, bounds=bounds, method='highs')
            assert maximum.success
            found.append((minimum.fun, -maximum.fun))
    merged = []
    for lo, hi in sorted(found):
        if merged and lo <= merged[-1][1] + 1.e-9:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def test_interval_projection():
    size = 0.08
    domain = (-2.1, 2.8)
    designs = [
        # Independent profiles, incompatible simultaneous axes, known phase,
        # angular chart boundaries, negative times and tied observation times.
        ([0, 0.58, 1.61], [1.55, 0.12, -1.2], [.81,.79,.63], None, False),
        ([0.45, 1.4], [0.22, 0.54], [.9,.87], None, False),
        ([0.72, 0.0, 0.72], [0.04, 1.55, 0.08], [.84,.76,.72], 1.56, True),
        ([1.15, -0.28], [-0.11, 0.23], [.85,.83], -0.11, False),
        ([0.4, 0.4], [0.08, 0.76], [.91,.91], None, False),
        ([0, 1.2], [1.55, 0.04], [.85, 0.0], None, False),
        ([1.45, 0.3], [0.0, 0.04], [0.0, 0.0], -1.3, True)
    ]
    for times, axes, radii, phase, center in designs:
        counts = np.arange(82,82+len(times))
        widths = []
        mats = [covariance(a,r) for a,r in zip(axes,radii)]
        for r,n in zip(radii, counts):
            df = n-1-int(center)
            critical = student_t.isf(size/(2*len(times)),df)
            if r == 0:
                widths.append(None)
                continue
            sine = critical*np.sqrt((1-r)*(1+r))/(r*np.sqrt(df))
            widths.append(None if sine >= 1 else np.arcsin(sine)/2)
        expected = projected_lp(times, axes, widths, domain, phase)
        actual = gaussian_rate_set(times, counts, mats, domain, alpha=size,
                                   estimated_means=center, phase=phase)
        assert_allclose(np.asarray(actual).reshape(-1,2),
                        np.asarray(expected).reshape(-1,2), atol=5e-9, rtol=1e-10)

        for scale in [1e-160, 1e155]:
            scaled = gaussian_rate_set(times, counts, np.asarray(mats)*scale, domain,
                                       alpha=size, estimated_means=center, phase=phase)
            assert_allclose(np.asarray(actual).reshape(-1,2),
                            np.asarray(scaled).reshape(-1,2), atol=5e-9)

    # A true endpoint on the critical threshold must survive numerical rounding.
    n, r, phi = 200, 0.8, -np.pi
    width = np.arcsin(student_t.isf(.025, n-1)*np.sqrt(1-r**2)/(r*np.sqrt(n-1)))/2
    boundary = gaussian_rate_set([1], [n], [covariance(phi+width,r)],
                                 (-.1,0), phase=phi)
    assert any(lo <= 0 <= hi for lo,hi in boundary)


def test_pivot_and_moments():
    # Direct Student-correlation statistic at a known phase and finite rate grid.
    rng = np.random.default_rng(50813)
    times = np.array([0.31, 1.18, 1.61])
    phase = 1.49
    for center in [True,False]:
        groups = []
        for t, n in zip(times, [35,82,53]):
            pop = covariance(phase + 0.32*t, .77)
            latent_mean = [2.75,-1.1] if center else [0,0]
            groups.append(rng.multivariate_normal(latent_mean,pop,size=n))
        n, mats = sample_matrices(groups, center=center)
        for group, fitted in zip(groups, mats):
            expect = np.cov(group.T) if center else group.T @ group / len(group)
            assert_allclose(fitted, expect, atol=1e-12)
        intervals = gaussian_rate_set(times,n,mats,(-2,2),alpha=.05,
                                      estimated_means=center,phase=phase)
        df = n - 1 - int(center)
        crit = student_t.isf(.05/(2*len(n)), df)
        for rate in np.linspace(-2,2,173):
            direct = True
            for k,(g,t) in enumerate(zip(groups,times)):
                theta = phase + rate*t
                cs,sn = np.cos(theta),np.sin(theta)
                yy = g @ np.array([[cs,-sn],[sn,cs]])
                if center:
                    yy -= yy.mean(axis=0)
                corr = yy[:,0] @ yy[:,1] / (np.linalg.norm(yy[:,0])*np.linalg.norm(yy[:,1]))
                direct &= abs(corr)*np.sqrt(df[k]/(1-corr**2)) <= crit[k]
            assert bool(direct) == any(lo <= rate <= hi for lo,hi in intervals)


def test_affinity_bounds():
    # Closed-form Bhattacharyya coefficient against the determinant formula.
    rng = np.random.default_rng(7)
    for _ in range(50):
        a = rng.uniform(.5, 3)
        r = rng.uniform(0, .99) * a
        theta, delta = rng.uniform(0, np.pi), rng.uniform(-3, 3)
        first, second = covariance(theta, r, a), covariance(theta + delta, r, a)
        determinant = np.linalg.det
        matrix_bc = determinant(first)**.25 * determinant(second)**.25 / np.sqrt(determinant((first + second) / 2))
        assert_allclose(matrix_bc, (1 + r**2 * np.sin(delta)**2 / (a**2 - r**2))**-.5, rtol=1e-12)
    # d(h) never exceeds the Pinsker bound and stays below one.
    psi = np.r_[0, np.logspace(-8, 3, 400)]
    assert np.all(tv_bound(psi) <= np.minimum(1, np.sqrt(psi) / 2) + 1e-15)
    assert np.all(tv_bound(psi[psi < 100]) < 1)
    assert_allclose(exclusion_cap(0.), .05)
    # The exact phase-profiled Bhattacharyya distance is at most Psi/8 (full-matrix check).
    times, counts, radii = np.array([0., .3, .8, 1.1]), np.array([40, 25, 60, 33]), np.array([.4, .3, .2, .1])
    for h in (.4, 1.7, 3.0):
        psi_h = separation(h, times, counts, radii, 1.)[0]
        q = 4 * counts * radii**2 / (1 - radii**2)
        offset = -np.angle(np.exp(2j * h * times) @ q) / 2
        distance = 0.
        for t, n, r in zip(times, counts, radii):
            first, second = covariance(0.2, r), covariance(0.2 + offset + h*t, r)
            distance += n * (np.linalg.slogdet((first + second) / 2)[1]
                             - (np.linalg.slogdet(first)[1] + np.linalg.slogdet(second)[1]) / 2) / 2
        assert distance <= psi_h / 8 + 1e-12
    # The Hellinger-based risk bound dominates the Pinsker-based bound on the same grid.
    domain = (-np.pi, np.pi)
    bound, gap = risk_lower_bound(times, counts, radii, 1., domain, grid_size=2049)
    grid = np.linspace(0, 2*np.pi, 2049)
    pinsker = np.max(grid**2 * (1 - np.minimum(1, np.sqrt(separation(grid, times, counts, radii, 1.)[0]) / 2)) / 4)
    assert bound >= pinsker - 1e-15 and 0 <= gap <= 2*np.pi
    # With no excitation every honest set must cover (1 - alpha) of the domain on average.
    assert_allclose(length_lower_bound(0., times, counts, radii * 0, 1., domain), .95 * 2*np.pi, rtol=1e-9)
    assert_allclose(risk_lower_bound(times, counts, radii * 0, 1., domain)[0], np.pi**2, rtol=1e-12)
    # Both end points are exact aliases. Ordinary two-node trapezoidal
    # quadrature gives 0.95*pi, far above the actual theorem integral.
    from scipy.integrate import quad
    design = ([0., 1.], [10000, 10000], [.5, .5], 1.)
    weight = 4 * 10000 / 3
    def integrand(gap):
        psi = weight * (1 - abs(np.cos(gap)))
        return max(0., .95 - np.sqrt(-np.expm1(-psi / 4)))
    integral = 2 * quad(integrand, 0, np.pi/2, points=[.05], epsabs=1e-11)[0]
    coarse = length_lower_bound(0., *design, (0., np.pi), grid_size=2)
    fine = length_lower_bound(0., *design, (0., np.pi), grid_size=20001)
    assert 0 < coarse <= fine <= integral + 1e-10
    assert fine > .99 * integral
    # At this non-alias gap 1 - d rounds to zero when evaluated directly.
    positive_risk, maximizing_gap = risk_lower_bound(*design, (0., .2), grid_size=2)
    assert positive_risk > 0 and maximizing_gap == .2


def test_pair_certificate():
    rng = np.random.default_rng(11)
    domain = (-np.pi, np.pi)
    for _ in range(60):
        k = int(rng.integers(2, 6))
        times = np.sort(rng.uniform(0, 1.5, k))
        counts = rng.integers(50, 5000, k)
        radii = rng.uniform(0, .5, k)
        lower, upper = design_bounds(times, counts, radii, 1., domain, intervals=1024)
        certificate = pair_certificate(times, counts, radii, 1., domain)
        information = separation(0., times, counts, radii, 1.)[1]
        # Both the certificate and the interval bound are lower bounds on kappa; every direct
        # evaluation of Psi(h)/h^2 is an upper bound.
        gaps = np.linspace(1e-3, 2*np.pi, 20001)
        direct = np.min(separation(gaps, times, counts, radii, 1.)[0] / gaps**2)
        assert certificate <= min(upper, direct) * (1 + 1e-9) + 1e-12
        assert lower <= min(upper, direct) * (1 + 1e-9) + 1e-12 and upper <= information * (1 + 1e-12)
    # Two-time closed form, and no certificate without an unambiguous pair.
    counts, radii = np.array([300, 700]), np.array([.2, .1])
    q = 4 * counts * radii**2 / (1 - radii**2)
    for gap in (.1, .25, .4):
        expected = q[0] * q[1] * np.sin(2*np.pi*gap)**2 / (4*np.pi**2 * q.sum())
        assert_allclose(pair_certificate([0, gap], counts, radii, 1., domain), expected, rtol=1e-12)
    assert pair_certificate([0, .5, 1.], [300]*3, [.2]*3, 1., domain) == 0.


def test_paired_divergence():
    # Average the conditional Gaussian divergences over |X|^2 / a ~ chi-square(2) by quadrature.
    from scipy.integrate import quad
    a, damping, lag, pairs = 1.3, 1.0, .37, 3
    c = np.exp(-damping * lag)
    variance = a - c**2 / a
    for h in (.3, 2.0, np.pi, 2*np.pi/lag):
        shift = 4 * (c / a)**2 * np.sin(h * lag / 2)**2
        kl = quad(lambda u: np.exp(-u/2)/2 * shift * a * u / (2 * variance), 0, np.inf)[0]
        bc = quad(lambda u: np.exp(-u/2)/2 * np.exp(-shift * a * u / (8 * variance)), 0, np.inf)[0]
        psi, bhattacharyya = paired_divergence(h, lag, pairs, a, damping)
        assert_allclose(psi / 2, pairs * kl, rtol=1e-7, atol=1e-12)
        assert_allclose(bhattacharyya, -pairs * np.log(bc), rtol=1e-7, atol=1e-12)
        assert bhattacharyya <= psi / 8 + 1e-15
    # At a=1, directly subtracting exp(-2*lambda*tau) from one can give zero.
    tiny_lag = 1e-18
    psi, distance = paired_divergence(2., tiny_lag, 3, 1., 1.)
    assert_allclose(psi, 12 * tiny_lag, rtol=1e-12, atol=0)
    assert_allclose(distance, psi / 8, rtol=1e-12, atol=0)
    with np.testing.assert_raises(ValueError):
        paired_divergence(1., lag, 1.5, a, damping)


def test_ordered_projection():
    # Direct Student pivot and variance-ratio gate on a (rate, phase) grid.
    from scipy.stats import f as fisher
    rng = np.random.default_rng(23)
    for _ in range(12):
        k = int(rng.integers(2, 4))
        times = np.sort(rng.uniform(0, 1.5, k))
        counts = rng.integers(30, 300, k)
        truth, phase = rng.uniform(-2, 2), rng.uniform(0, np.pi)
        radii = rng.uniform(.05, .5, k)
        groups = [rng.multivariate_normal([0, 0], covariance(phase + truth*t, r), n)
                  for t, r, n in zip(times, radii, counts)]
        n, matrices = sample_matrices(groups)
        intervals = gaussian_rate_set(times, n, matrices, (-2.5, 2.5), ordered=True)
        alpha_k = 1 - .95**(1 / k)
        eta = .1 * alpha_k
        gamma = (alpha_k - eta) / (1 - eta)
        rates = np.linspace(-2.5, 2.5, 151)
        phases = np.linspace(0, np.pi, 2880, endpoint=False)
        accepted = np.ones((len(rates), len(phases)), bool)
        for t, m, size in zip(times, matrices, n):
            theta = phases[None, :] + rates[:, None] * t
            cs, sn = np.cos(theta), np.sin(theta)
            m11 = m[0, 0]*cs*cs + 2*m[0, 1]*cs*sn + m[1, 1]*sn*sn
            m22 = m[0, 0]*sn*sn - 2*m[0, 1]*cs*sn + m[1, 1]*cs*cs
            m12 = (m[1, 1] - m[0, 0])*cs*sn + m[0, 1]*(cs*cs - sn*sn)
            statistic = np.sqrt(size - 1) * m12 / np.sqrt(m11*m22 - m12**2)
            accepted &= (np.abs(statistic) <= student_t.isf(gamma/2, size - 1)) & \
                        (m11 / m22 >= fisher.ppf(eta, size, size))
        for rate, found in zip(rates, accepted.any(axis=1)):
            if found:
                assert any(lo - 1e-9 <= rate <= hi + 1e-9 for lo, hi in intervals), (rate, intervals)


if __name__ == '__main__':
    for case in (test_separation, test_design_bounds, test_amplitude_profile, test_interval_projection,
                 test_pivot_and_moments, test_affinity_bounds, test_pair_certificate, test_paired_divergence,
                 test_ordered_projection):
        case()
        print(f'{case.__name__} passed')
