"""Cohort bootstrap of the palbociclib design comparison with small-sample-valid arcs.

    python drug-robustness/cohort_bootstrap_valid.py       # about 15 minutes

As R2 of drug_robustness.py (200 cohorts of 73 tracks resampled with replacement, each re-planned
with its own dense reference and 1,000 destructive replays at n = 12 and 24), but every design
is judged with studentized-bootstrap angle arcs, which keep nominal coverage at these sizes
(arc-validity.csv), so that no design gains or loses through under-coverage. Designs: the
unweighted spectral window, PPS weighted by untreated or treated information, and the early
quarter turn. Output: drug-robustness/results/cohort-bootstrap-valid.csv.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import drug_robustness as dr  # noqa: E402

DESIGNS = ("Unweighted window", "PPS, untreated weights", "PPS, treated weights", "Quarter turn, early")


def main():
    groups = dr.load_groups()
    drug, control = groups["drug"], groups["0303"]
    z_ctrl = dr.complex_matrix(list(control.values()), dr.START + dr.SPAN + 1)
    q_control = dr.per_cell_information(z_ctrl[:, dr.WINDOW])
    ids = sorted(drug)
    z_all = dr.complex_matrix([drug[i] for i in ids], dr.START + dr.SPAN + 1)
    rng = np.random.default_rng(dr.SEED + 11)
    rows = []
    for b in range(200):
        pick = rng.integers(len(ids), size=len(ids))
        z = z_all[pick]
        designs, psi60 = dr.plan(z, q_control)
        for n in (12, 24):
            draw = None
            record = dict(cohort=b, n=n)
            for name in DESIGNS:
                frames = designs[name]
                truth = dr.span_rate(z, frames)
                ev, draw = dr.replay_events(z, frames, truth, n, 1000, rng, "angle (studentized bootstrap)", draw)
                key = name.lower().replace(", ", "_").replace(" ", "_")
                record[f"{key}_frames"] = " ".join(map(str, frames))
                record[f"{key}_kept"] = float(ev["kept"].mean())
                record[f"{key}_both"] = float(ev["both"].mean())
                record[f"{key}_psi60"] = psi60[name]
            rows.append(record)
        if b % 20 == 19:
            print(f"cohort {b + 1}/200", flush=True)
    dr.write_csv(dr.RESULTS / "cohort-bootstrap-valid.csv", rows)


if __name__ == "__main__":
    main()
