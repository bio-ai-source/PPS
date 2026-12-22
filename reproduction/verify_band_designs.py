"""Continuous-band certificates for the four-visit and SCN designs (Notes 3, 5 and 10).

Each design uses one cell per visit as the common normalization. Floating-point
search only proposes witness gaps. All comparisons use interval arithmetic.
"""
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
from mpmath import iv


def certify(menu, winner, scale, weights, harmonic, lower, upper, intervals,
            floor, cap, factor=1):
    """Prove a lower bound for the winner and an upper bound for every rival."""
    step = (upper - lower) / intervals
    if not step > 0:
        raise ValueError("Invalid gap grid.")
    floor, cap = iv.mpf(floor), iv.mpf(cap)
    if not floor > cap or winner not in menu:
        raise ValueError("Invalid winner or overlapping bounds.")

    def score(t, w, i):
        h = lower + i * step
        phases = [harmonic * h * x for x in t]
        real = sum(u * iv.cos(a) for u, a in zip(w, phases))
        imag = sum(u * iv.sin(a) for u, a in zip(w, phases))
        return (sum(w) - iv.sqrt(real**2 + imag**2)) / 2

    for design in menu:
        t = [scale * k for k in design]
        w = [weights[k] for k in design]
        if design == winner:
            centre = sum(u*x for u, x in zip(w, t)) / sum(w)
            J = sum(u*(x-centre)**2 for u, x in zip(w, t))
            # On every mesh interval the minimum is at least the lower
            # endpoint score (smaller of the two) minus this remainder.
            remainder = J * (harmonic * step)**2 / 16
            for i in range(intervals + 1):
                if not factor * (score(t, w, i) - remainder) > floor:
                    raise ArithmeticError(f"Uncertified winner at grid index {i}")
        else:
            h = np.linspace(float(lower.mid), float(upper.mid), intervals + 1)
            a = np.outer(h, [float(x.mid) for x in t])
            z = np.exp(1j * harmonic * a) @ [float(u.mid) for u in w]
            i = int(np.argmax(np.abs(z)))
            if not score(t, w, i) < cap:
                raise ArithmeticError(f"Uncertified competitor {design}")
    print(f"{winner} among {len(menu)} designs: winner > {float(floor.mid):g}, "
          f"every competitor < {float(cap.mid):g}")


def main():
    iv.dps = 40
    ticks = [(0, a, b, 24) for a, b in combinations(range(2, 23), 2) if b-a >= 2]
    scale = iv.mpf(1) / 24
    rho = [iv.mpf('0.18') * iv.exp(-iv.mpf('1.8') * j * scale) for j in range(25)]
    q = [4*r**2 / (1-r**2) for r in rho]
    gamma = iv.log(1 + q[0]/4) / (q[0]/4)
    if len(ticks) != 190 or not gamma > iv.mpf('0.9836'):
        raise ValueError("Check the four-visit design parameters.")
    # The factor gamma applies only to the winner, bounding 8 times the
    # minimax exponent below. Each competitor is bounded above by its PPS.
    print("Four visits, 8 times the error exponent, Delta = pi/4 and pi/2")
    certify(ticks, (0, 8, 12, 24), scale, q, 2, iv.pi/2, 4*iv.pi, 4096,
            '0.0188', '0.01760', gamma)
    certify(ticks, (0, 5, 9, 24), scale, q, 2, iv.pi, 4*iv.pi, 4096,
            '0.0388', '0.03770', gamma)

    path = Path(__file__).parent / 'seq-circadian/results/planning-mean-information.csv'
    with path.open(newline='', encoding='utf-8') as f:
        weights = {int(r['time']): iv.mpf(r['p_cell']) for r in csv.DictReader(f)}
    if sorted(weights) != list(range(14, 59, 4)):
        raise ValueError("Check the SCN calendar.")
    print("SCN, minimum directional PPS at the archived pilot weights")
    certify(list(combinations(sorted(weights), 3)), (14, 42, 54), iv.mpf(1),
            weights, 1, iv.pi / 90, iv.mpf('22.6') * iv.pi / 180, 2060,
            '0.15093', '0.13897')


if __name__ == '__main__':
    main()
