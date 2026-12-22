"""Reproduce the reflection-based necessary counts in Supplementary Notes 3 and 4.

Run with python verify_reflection_bound.py (mpmath). No data files or random
draws are used. Interval arithmetic verifies each integer threshold by checking
the inequalities on the two sides of the crossing. Counts are per visit.
"""
from itertools import combinations
from mpmath import iv


def kl_per_block(times):
    """One cell at each time, h = pi, a = 1, epsilon = 0.20, lambda = 1."""
    t = [iv.mpf(value) for value in times]
    rho = [iv.mpf('0.20') * iv.exp(-2 * u) for u in t]
    q = [4 * r**2 / (1 - r**2) for r in rho]
    real = sum(w * iv.cos(2 * iv.pi * u) for w, u in zip(q, t))
    imag = sum(w * iv.sin(2 * iv.pi * u) for w, u in zip(q, t))
    modulus = iv.sqrt(real**2 + imag**2)
    direct = (sum(q) - modulus) / 4
    numerator = sum(q[i] * q[j] * iv.sin(iv.pi * (t[i] - t[j]))**2
                    for i, j in combinations(range(len(t)), 2))
    paired = numerator / (sum(q) + modulus)
    if not (direct > 0 and paired > 0 and
            direct.a <= paired.b and paired.a <= direct.b):
        raise ArithmeticError("The two KL representations disagree.")
    return paired


def main():
    iv.dps = 50
    alpha, beta = iv.mpf('0.05'), iv.mpf('0.80')
    variation = -2 * iv.log(1 - (beta - alpha)**2)
    reflection = -4 * iv.log(1 - (iv.sqrt(beta) - iv.sqrt(alpha))**2)
    print("Target rival exclusion = 0.80 at level 0.05")
    print(f"KL thresholds in nats: variation {float(variation.mid):.9f}, "
          f"reflection {float(reflection.mid):.9f}")
    cases = [(('0', '0.29', '0.73'), 98, 141),
             (('0', '1', '1.01'), 1209241, 1748996)]
    for times, n_tv, n_reflect in cases:
        D = kl_per_block(times)
        for threshold, n in [(variation, n_tv), (reflection, n_reflect)]:
            if not ((n - 1) * D < threshold and n * D >= threshold):
                raise ArithmeticError(f"Uncertified crossing at {n}, times {times}")
        print(f"({', '.join(times)}): KL per block = {float(D.mid):.12g} nats, "
              f"variation >= {n_tv:,}, reflection >= {n_reflect:,} cells per visit")


if __name__ == '__main__':
    main()
