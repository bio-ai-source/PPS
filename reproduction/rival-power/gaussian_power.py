"""Simple-pair Gaussian rejection-power ceilings for the paper's three-visit designs.

From any directory, run `python path/to/rival-power/gaussian_power.py`.
Independent draws from 2 by 2 Wishart matrices and an F-law special case
check the numerical inversion. Outputs are written next to this script.
"""
from pathlib import Path
import csv
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import f

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
ALPHA = .05


class LogLikelihoodRatio:
    """Law of log(dP/dQ) under P. Assumes a non-degenerate equal-spectrum pair."""

    def __init__(self, a, radii, counts, angle_differences):
        radii = np.asarray(radii, float)
        counts = np.asarray(counts, int)
        contrast = radii / np.sqrt((a - radii) * (a + radii))
        x = contrast * np.abs(np.sin(angle_differences))
        log_root = 2 * np.arcsinh(x)
        coefficients = np.r_[np.expm1(log_root), np.expm1(-log_root)] / 2
        self.df = np.tile(counts, 2)
        self.mean = 2 * np.dot(counts, x**2)
        self.sd = np.sqrt(2 * np.dot(self.df, coefficients**2))
        if self.sd == 0:
            raise ValueError('Identical laws have power alpha; handle exact aliases separately.')
        self.weights = coefficients / self.sd
        self.cutoff = 4.
        # Integral of |CF|/t beyond T is <= |CF(T)| / D(T), where D is the
        # magnitude of its log-log slope, increasing in t for chi-square sums.
        while True:
            y2 = (2 * self.cutoff * self.weights)**2
            envelope = np.exp(-.25 * np.dot(self.df, np.log1p(y2)))
            slope = .5 * np.dot(self.df, y2 / (1 + y2))
            if envelope / (np.pi * slope) < 1e-13:
                break
            self.cutoff *= 2

    def probability(self, z, upper=False):
        """CDF or survival function of standardized L by characteristic-function inversion."""
        def integrand(t):
            if t == 0:
                return -z
            y = 2 * t * self.weights
            # Separately centering each chi-square term avoids subtracting large means.
            phase = .5 * np.dot(self.df, np.arctan(y) - y) - t*z
            log_size = -.25 * np.dot(self.df, np.log1p(y*y))
            return np.exp(log_size) * np.sin(phase) / t

        integral, error = quad(integrand, 0, self.cutoff, epsabs=2e-12,
                               epsrel=2e-12, limit=400)
        if error > 3e-10:
            raise ArithmeticError(f'Inversion error estimate is {error:g}.')
        sign = 1 if upper else -1
        return np.clip(.5 + sign * integral / np.pi, 0., 1.)

    def ceiling(self, alpha):
        # Under Q the distribution of L is exactly that of -L under P.
        q = brentq(lambda z: self.probability(z) - alpha, -12, 12, xtol=2e-12)
        critical = -(self.mean + self.sd * q)
        power = self.probability((critical - self.mean) / self.sd, upper=True)
        return critical, power


def pair_at_gap(times, counts, radii, a, h):
    times = np.asarray(times, float)
    weights = 4 * np.asarray(counts) * radii**2 / ((a-radii)*(a+radii))
    b = -np.angle(np.dot(weights, np.exp(2j * h * (times - times[0])))) / 2
    differences = b + h * (times - times[0])
    return LogLikelihoodRatio(a, radii, counts, differences), differences


def check_f_law():
    # With one nonzero angle mismatch L=U X - V Y. At zero the comparison
    # X/Y > V/U directly gives an independent F-law answer.
    a, r, n, angle = 1.3, .65, 160, .17
    law = LogLikelihoodRatio(a, [r], [n], [angle])
    s = r**2 / (a*a-r*r)
    inv_root = np.exp(-2 * np.arcsinh(np.sqrt(s) * np.abs(np.sin(angle))))
    exact = f.sf(inv_root, n, n)
    np.testing.assert_allclose(law.probability(-law.mean/law.sd, upper=True),
                               exact, atol=2e-11, rtol=0)


def direct_wishart_check():
    # Independent cross-check: score the *actual* log densities with scatter
    # matrices drawn in Cartesian coordinates, under P and separately under Q.
    times = np.array([0., 1., 1.01])
    n = 8000
    radii = .2 * np.exp(-2*times)
    law, deltas = pair_at_gap(times, [n]*len(times), radii, 1., np.pi)
    critical, limit = law.ceiling(ALPHA)
    rng = np.random.default_rng(28351)
    draws = 250000
    values = np.zeros((2, draws))
    for r, delta in zip(radii, deltas):
        p = np.diag([1+r, 1-r])
        cs, sn = np.cos(delta), np.sin(delta)
        rot = np.array([[cs, -sn], [sn, cs]])
        q = rot @ p @ rot.T
        contrast = np.linalg.inv(q)-np.linalg.inv(p)
        for j, pop in enumerate((p, q)):
            chol = np.linalg.cholesky(pop)
            scatter_contrast = chol.T @ contrast @ chol
            x = rng.chisquare(n, draws)
            z = rng.normal(size=draws)
            y = rng.chisquare(n-1, draws)
            values[j] += .5*(scatter_contrast[0,0]*x + 2*scatter_contrast[0,1]*np.sqrt(x)*z
                             + scatter_contrast[1,1]*(z*z+y))
    empirical = (values >= critical).mean(axis=1)
    for prob, expected in zip(empirical, (limit, ALPHA)):
        se = np.sqrt(expected*(1-expected)/draws)
        assert abs(prob-expected) < 5*se
    print(f'Independent matrix simulation at h=pi, n={draws} per law: '
          f'power {empirical[0]:.6f} (calculated {limit:.6f}), '
          f'size {empirical[1]:.6f} (nominal {ALPHA:.6f}).')


def write_outputs():
    source = PAPER / 'source-data' / 'validation-exclusion.csv'
    with source.open(newline='') as stream:
        designs = list(csv.DictReader(stream))
    columns = ['schedule', 'time_1', 'time_2', 'time_3', 'gap', 'size', 'profiled_KL',
               'tv_exclusion_cap', 'simple_pair_power', 'ordered_joint_fraction',
               'unordered_joint_fraction']
    with (HERE/'gaussian-power.csv').open('w', newline='') as stream:
        out = csv.writer(stream)
        out.writerow(columns)
        for row in designs:
            times = np.array([float(row[f'time_{k}']) for k in (1,2,3)])
            r = .2 * np.exp(-2*times)
            law, _ = pair_at_gap(times, [8000]*3, r, 1., np.pi)
            _, power = law.ceiling(ALPHA)
            np.testing.assert_allclose(law.mean, float(row['profiled_KL_to_rival']), rtol=1e-10)
            draws = int(row['draws'])
            out.writerow([row['schedule'], *times, np.pi, ALPHA, law.mean,
                          row['theorem_cap'], f'{power:.10f}',
                          int(row['ordered_joint'])/draws, int(row['unordered_joint'])/draws])
    print(f'Calculated {len(designs)} Gaussian simple-pair power ceilings.')


def write_oracle_counts():
    """Minimum equal counts giving the specified simple pair the requested power."""
    designs = {'Near alias': [0, 1, 1.01], 'Nonuniform': [0, .29, .73]}
    with (HERE/'oracle-counts.csv').open('w', newline='') as stream:
        out = csv.writer(stream)
        out.writerow(['schedule', 'time_1', 'time_2', 'time_3', 'gap', 'size',
                      'target_power', 'cells_per_visit', 'power_with_one_fewer', 'power_at_count'])
        for name, times in designs.items():
            radii = .2 * np.exp(-2*np.array(times))
            def power(n):
                return pair_at_gap(times, [n]*3, radii, 1., np.pi)[0].ceiling(ALPHA)[1]
            for target in (.8, .9):
                # Multiplying every time's count by n leaves the phase choice fixed.
                # A simple-pair test can discard the extra observations, so its
                # optimal power is nondecreasing in n. Zero observations give alpha.
                low, high = 0, 8000
                while power(high) < target:
                    low, high = high, 2*high
                while high > low + 1:
                    middle = (low + high) // 2
                    if power(middle) < target:
                        low = middle
                    else:
                        high = middle
                before = power(low) if low else ALPHA
                after = power(high)
                assert before < target <= after
                out.writerow([name, *times, np.pi, ALPHA, target, high, before, after])


if __name__ == '__main__':
    check_f_law()
    direct_wishart_check()
    write_outputs()
    write_oracle_counts()
