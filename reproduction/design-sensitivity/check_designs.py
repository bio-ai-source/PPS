"""Check optimal schedules using an independent grid with a curvature bound."""
import csv
import os
from pathlib import Path

for thread_option in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[thread_option] = "1"
import numpy as np

def main(results):
    with (results / "selected-schedules.csv").open() as src:
        reported = list(csv.DictReader(src))
    gaps = np.linspace(np.pi / 2, 4 * np.pi, 4097)
    delta = gaps[1] - gaps[0]
    all_times = np.arange(25) / 24
    kernel = np.exp(2j * gaps[:, None] * all_times)
    raw_scores = []
    for damping in sorted({float(r["planning_damping"]) for r in reported}):
        bounds = {}
        for first in range(2, 21):
            for second in range(first + 2, 23):
                ticks = np.array([0, first, second, 24])
                t = all_times[ticks]
                radii = 0.18 * np.exp(-2 * damping * t)
                q = 4 * 1600 * radii**2 / (1 - radii**2)
                p = q / q.sum()
                variance = np.dot(p, (t - np.dot(p, t))**2)
                w0 = np.abs(kernel[:, ticks] @ p).max()
                # If F(h)=|sum p_k exp(2iht_k)|^2, |F''| <= 8 Var_p(t).
                # Linear interpolation error on each grid cell is <= Var_p(t) delta^2.
                w1 = min(1., np.sqrt(w0**2 + variance * delta**2))
                deficit = np.array([max(0., 1 - w1), max(0., 1 - w0)])
                bounds[first, second] = {"Weighted window": deficit, "PPS": deficit * (q.sum()/4)}
        for row in (r for r in reported if float(r["planning_damping"]) == damping):
            key = int(row["first_tick"]), int(row["second_tick"])
            rule = row["rule"]
            lo = bounds[key][rule][0]
            rival_hi = max(score[rule][1] for alt, score in bounds.items() if alt != key)
            margin = lo - rival_hi
            assert margin > 0, (damping, rule, margin)
            raw_scores.append(dict(planning_damping=damping, rule=rule,
                first_tick=key[0], second_tick=key[1], winner_lower=lo,
                maximum_other_upper=rival_hi, guaranteed_score_margin=margin))
    with (results / "design-grid-check.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=raw_scores[0])
        writer.writeheader()
        writer.writerows(raw_scores)
    print(f"Separated all {len(raw_scores)} winning schedules from every rival using curvature bounds.")


if __name__ == "__main__":
    main(Path(__file__).resolve().parent / "results")
