"""Middle-visit choices that are robust to uncertainty in the declared tolerance (nine RPE1 acquisitions).

    python pilot-light/ladder_robust.py      # about 3 minutes

The history tolerance-aware plan (ladder_tolerance_aware.py) predicts success with the largest
required tolerance among the other eight acquisitions. Two alternatives were fixed before any
outcome was computed; both use the other eight acquisitions only:
  max-min       the middle visit maximizing the smaller of the two predicted probabilities of
                keeping the reference and excluding both +-60 deg/h rivals, computed with the
                median and with the maximum of the other acquisitions' required tolerances at the
                schedule (Gaussian snapshot-moment model of the pooled other acquisitions, slope
                uncertainty = between-acquisition s.d., Monte Carlo draws of ladder_tolerance_aware.py);
  margin        the middle visit maximizing the overlap margin Lambda(60 deg/h)/4 - eta_hist, with
                eta_hist the maximum required tolerance of the other acquisitions at the schedule.
Ties are broken by the larger predicted success (max-min) or the larger history Psi (margin), then
by the earlier middle visit. Outcomes are read from results/ladder-middle-scan.csv (the published
destructive draws, Wald arcs widened by the historical tolerance), at n = 50 and 100 and both
window origins, and compared on the same acquisitions with the quarter turns and the history
tolerance-aware plan.

Output: results/ladder-robust.csv
"""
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
from ladder import MC  # noqa: E402
from ladder_tolerance_aware import predict  # noqa: E402
from prospective_prediction import FRACTIONS, MIDDLE, Pilot  # noqa: E402


def run(item):
    ai, name = item
    groups = cm.acquisitions()
    others = [a for a in cm.ACQUISITIONS if a != name]
    dest = cm.split(sorted(cm.population(name)), FRACTIONS)[2]
    rows = []
    for origin in cm.ORIGINS:
        lines, pooled = {}, []
        for a in others:
            z = cm.complex_matrix(groups[a], sorted(groups[a]), 79)
            lines[a] = cm.dense_line(z, origin)
            pooled.append(z)
        hist = Pilot(np.concatenate(pooled), origin)
        slope_sd = float(np.std([lines[a]["slope"] for a in others], ddof=1))
        rng = np.random.default_rng(cm.seed(43, ai, origin))          # the draws of ladder_tolerance_aware.py
        normals = rng.standard_normal((MC, 3, 2))
        shifts = rng.standard_normal(MC)
        for n in ((50, 100) if len(dest) >= 300 else (50,)):
            best_mm, best_mg = None, None
            for m in MIDDLE:
                frames = (0, m, 72)
                tols = [cm.required_tolerance(lines[a]["angle"], frames, lines[a]["slope"]) for a in others]
                p_med = predict(hist, frames, n, slope_sd, normals, shifts, float(np.median(tols)))[3]
                p_max = predict(hist, frames, n, slope_sd, normals, shifts, float(np.max(tols)))[3]
                key_mm = (round(float(min(p_med, p_max)), 6), round(float(max(p_med, p_max)), 6), -m)
                margin = cm.overlap_threshold(frames) - float(np.max(tols))
                key_mg = (round(margin, 9), hist.psi_min(frames, n), -m)
                if best_mm is None or key_mm > best_mm[0]:
                    best_mm = (key_mm, m)
                if best_mg is None or key_mg > best_mg[0]:
                    best_mg = (key_mg, m)
            for rule, best in (("max-min over tolerances", best_mm), ("overlap margin", best_mg)):
                rows.append(dict(acquisition=name, origin=origin, n=n, rule=rule, tolerance="historical",
                                 middle_frame=best[1], criterion=best[0][0]))
    return rows


def main():
    start = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=1) as pool:
        for r in pool.map(run, list(enumerate(cm.ACQUISITIONS))):
            rows += r
    plan = pd.DataFrame(rows)
    scan = pd.read_csv(HERE / "results" / "ladder-middle-scan.csv", dtype={"acquisition": str})
    out = plan.merge(scan, on=["acquisition", "origin", "n", "middle_frame", "tolerance"], how="left")
    out.to_csv(HERE / "results" / "ladder-robust.csv", index=False)
    for (origin, n, rule), g in out.groupby(["origin", "n", "rule"]):
        print(f"origin {origin} n {n} {rule:26s} median dual {100 * g.kept_excl_both.median():5.1f} "
              f"[{100 * g.kept_excl_both.min():.1f}-{100 * g.kept_excl_both.max():.1f}] kept {100 * g.kept.median():5.1f} "
              f"middles {sorted(g.middle_frame.tolist())}")
    print(f"done ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
