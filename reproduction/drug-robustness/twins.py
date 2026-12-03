"""Tied twins of the unweighted spectral window for the palbociclib-treated cohort.

    python drug-robustness/twins.py

The unweighted window score |sum_k exp(2 i h t_k)| / 3 over the rival band is unchanged by
time reversal and translation of a schedule, so the band optimum (0, 9, 27) (window frames, 5 min)
ties with (0, 18, 27) inside the search space (first visit at window start) and with the mirrored
(45, 63, 72). This script confirms the ties and scores every twin with the same destructive
replays and arcs as power_curves in drug_robustness.py (in-sample reference, 2,000 replays,
studentized-bootstrap and delta-method arcs). Output: drug-robustness/results/window-twins.csv.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import drug_robustness as dr  # noqa: E402

TWINS = {"Unweighted window": (0, 9, 27), "Unweighted window, tied twin": (0, 18, 27),
         "Unweighted window, mirrored": (45, 63, 72)}


def unweighted_score(frames):
    t = np.asarray(frames) / 12
    h = np.deg2rad(dr.dg.BAND)
    return float(np.min(1 - np.abs(np.exp(2j * h[:, None] * t[None, :]).sum(axis=1)) / 3))


def main():
    groups = dr.load_groups()
    drug = groups["drug"]
    z = dr.complex_matrix([drug[i] for i in sorted(drug)], dr.START + dr.SPAN + 1)
    q = dr.per_cell_information(z[:, dr.WINDOW])
    rng = np.random.default_rng(dr.SEED + 7)
    rows = []
    for n in (12, 16, 20, 24):
        draw = None
        for name, frames in TWINS.items():
            truth = dr.span_rate(z, frames)
            for method in ("angle (delta method)", "angle (studentized bootstrap)"):
                ev, draw = dr.replay_events(z, frames, truth, n, 2000, rng, method, draw)
                rows.append(dict(design=name, frames=" ".join(map(str, frames)), n=n, arc_method=method,
                                 unweighted_band_score=unweighted_score(frames),
                                 psi60_per_cell=float(dr.dg.psi_per_cell(frames, q[list(frames)], dr.RIVAL)[0]),
                                 reference_rate=truth, kept=float(ev["kept"].mean()),
                                 both_excluded=float(ev["both"].mean())))
                print(rows[-1], flush=True)
    dr.write_csv(dr.RESULTS / "window-twins.csv", rows)


if __name__ == "__main__":
    main()
