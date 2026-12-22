"""Cohort bootstrap of the palbociclib design comparison with bootstrap-calibrated profile-likelihood sets.

    python drug-robustness/cohort_bootstrap_plr.py       # about 30 minutes with 4 workers

As cohort_bootstrap_valid.py (200 cohorts of 73 tracks resampled with replacement, each re-planned
with its own dense references), but every design is analysed with the bootstrap-calibrated
profile-likelihood set of plr_bootstrap.py (1,000 destructive replays per cohort and budget,
B = 199 within-visit resamples per replay), at 16 and 24 cells per visit. Each cohort has its own
seed, so results do not depend on how cohorts are distributed over worker processes.
Output: drug-robustness/results/cohort-bootstrap-plr.csv
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import drug_robustness as dr  # noqa: E402
from plr_bootstrap import plr_sets  # noqa: E402

DESIGNS = ("Unweighted window", "PPS, untreated weights", "PPS, treated weights", "Quarter turn, early")
TRIALS = 1000
COHORTS = 200
WORKERS = 4
_STATE = {}


def _setup():
    groups = dr.load_groups()
    drug, control = groups["drug"], groups["0303"]
    z_ctrl = dr.complex_matrix(list(control.values()), dr.START + dr.SPAN + 1)
    _STATE["q_control"] = dr.per_cell_information(z_ctrl[:, dr.WINDOW])
    ids = sorted(drug)
    _STATE["z_all"] = dr.complex_matrix([drug[i] for i in ids], dr.START + dr.SPAN + 1)


def cohort(b):
    if not _STATE:
        _setup()
    z_all, q_control = _STATE["z_all"], _STATE["q_control"]
    rng = np.random.default_rng([dr.SEED + 31, b])
    z = z_all[rng.integers(len(z_all), size=len(z_all))]
    designs, psi60 = dr.plan(z, q_control)
    rows = []
    for n in (16, 24):
        order = np.argsort(rng.random((TRIALS, len(z))), axis=1)[:, :3 * n].reshape(TRIALS, 3, n)
        record = dict(cohort=b, n=n)
        for name in DESIGNS:
            frames = designs[name]
            truth = dr.span_rate(z, frames)
            values = np.stack([z[order[:, slot], dr.START + f] for slot, f in enumerate(frames)], axis=1)
            kept, both, _ = plr_sets(values, np.asarray(frames) / 12, truth, rng)
            key = name.lower().replace(", ", "_").replace(" ", "_")
            record[f"{key}_frames"] = " ".join(map(str, frames))
            record[f"{key}_kept"] = float(kept.mean())
            record[f"{key}_both"] = float(both.mean())
            record[f"{key}_psi60"] = psi60[name]
        rows.append(record)
    return rows


def main():
    start = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for i, r in enumerate(pool.map(cohort, range(COHORTS))):
            rows += r
            if i % 20 == 19:
                print(f"cohort {i + 1}/{COHORTS} ({time.time() - start:.0f} s)", flush=True)
    dr.write_csv(dr.RESULTS / "cohort-bootstrap-plr.csv", rows)


if __name__ == "__main__":
    main()
