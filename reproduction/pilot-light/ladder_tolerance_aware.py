"""Tolerance-aware planning: choose the middle visit for the analysis that will actually be run.

    python pilot-light/ladder_tolerance_aware.py      # about 2 minutes

The baseline prospective plan (and the "historical" rule of ladder.py) selects the middle visit
by the predicted success of confidence sets WITHOUT tolerance, whereas the primary evaluation
widens every per-visit arc by a declared tolerance. Here the Gaussian snapshot-moment
prediction includes the declared tolerance of each candidate schedule, so the planner optimizes
the inference that will be used:
  dense pilot, tolerance-aware   pilot moments and the pilot's own tolerance at each schedule
  history, tolerance-aware       pooled other acquisitions and the historical tolerance
Selection rule (fixed in advance): largest predicted probability of keeping the reference and
excluding both +-60 deg/h rivals; ties broken by larger Psi. Outcomes are read from
results/ladder-middle-scan.csv (the held-out destructive draws, scored with the same tolerance).

Output: results/ladder-tolerance-aware.csv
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
from ladder import MC, historical_inputs  # noqa: E402
from prospective_prediction import FRACTIONS, MIDDLE, Pilot  # noqa: E402


def predict(pilot, frames, n, slope_sd, normals, shifts, tolerance):
    f = list(frames)
    cov = pilot.cell_cov[f] / n
    chol = np.linalg.cholesky(cov + 1e-18 * np.eye(2))
    noise = np.einsum("kij,dkj->dki", chol, normals)
    draws = pilot.moment[f][None, :] + noise[..., 0] + 1j * noise[..., 1]
    centres, radii = cm.gaussian_moment_arcs(draws, cov[None, :, :, :])
    delta = np.deg2rad(slope_sd * shifts)
    centres = centres - delta[:, None] * (np.asarray(frames) / 12)[None, :]
    return cm.evaluate(centres, radii, frames, pilot.slope, tolerance).mean(axis=0)


def run(item):
    ai, name = item
    tracks = cm.population(name)
    pilot_ids, gold_ids, dest_ids = cm.split(sorted(tracks), FRACTIONS)
    zp = cm.complex_matrix(tracks, pilot_ids, 79)
    rows = []
    for origin in cm.ORIGINS:
        dense = Pilot(zp, origin)
        boot = np.random.default_rng(cm.seed(3, ai, origin))
        boot_ids = boot.integers(len(zp), size=(200, len(zp)))
        sd_pilot = float(np.std([Pilot(zp[i], origin).slope for i in boot_ids], ddof=1))
        sd_gold = sd_pilot * np.sqrt(len(pilot_ids) / len(gold_ids))
        hist, hist_sd, hist_tol = historical_inputs(name, origin)
        rng = np.random.default_rng(cm.seed(43, ai, origin))
        normals = rng.standard_normal((MC, 3, 2))
        shifts = rng.standard_normal(MC)
        for n in ((50, 100) if len(dest_ids) >= 300 else (50,)):
            for rule, model, sd, tol_fn, tol_name in (
                    ("dense pilot, tolerance-aware", dense, sd_gold, dense.tolerance, "dense pilot"),
                    ("history, tolerance-aware", hist, hist_sd, hist_tol, "historical")):
                best = None
                for m in MIDDLE:
                    frames = (0, m, 72)
                    p = predict(model, frames, n, sd, normals, shifts, tol_fn(frames))[3]
                    key = (round(float(p), 6), model.psi_min(frames, n), m)
                    if best is None or key > best[0]:
                        best = (key, m, float(p))
                rows.append(dict(acquisition=name, origin=origin, n=n, rule=rule, tolerance=tol_name,
                                 middle_frame=best[1], predicted_kept_excl_both=best[2]))
    return rows


def main():
    start = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for r in pool.map(run, list(enumerate(cm.ACQUISITIONS))):
            rows += r
    plan = pd.DataFrame(rows)
    scan = pd.read_csv(HERE / "results" / "ladder-middle-scan.csv", dtype={"acquisition": str})
    out = plan.merge(scan, on=["acquisition", "origin", "n", "middle_frame", "tolerance"], how="left")
    out.to_csv(HERE / "results" / "ladder-tolerance-aware.csv", index=False)
    for (origin, n, rule), g in out.groupby(["origin", "n", "rule"]):
        print(f"origin {origin} n {n} {rule:30s} median dual {100 * g.kept_excl_both.median():5.1f} "
              f"[{100 * g.kept_excl_both.min():.1f}-{100 * g.kept_excl_both.max():.1f}] kept {100 * g.kept.median():5.1f} "
              f"middles {sorted(g.middle_frame.tolist())}")
    print(f"done ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
