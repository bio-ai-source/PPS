"""Check the fair design benchmark from its saved trial-level files.

1. Recompute every large-error count and mean squared error in results/performance.csv
   (four-visit OU benchmark) and results/config-b-performance.csv (RPE1-calibrated benchmark) from the trial files.
2. Assert that the seven archived rules reproduce schedule-benchmark/results/performance.csv
   exactly (counts) and to 1e-10 relative error (MSE).
3. Assert the equal-spacing floor of the PPS-risk large-error prediction (an exact alias at
   h = 3 pi contributes exactly 1/4) and re-derive the comparator selections that do not
   depend on simulation (unweighted window, PowerCHORD and Saunders schedules).

    python design-benchmark/check_design.py
"""
import csv
import gzip
import json
import os
import sys
from pathlib import Path

for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

import numpy as np
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(HERE))
import criteria as cr  # noqa: E402

RESULTS = HERE / "results"
REMOTE = np.pi / 2
WIDTH = 4 * np.pi


def rows(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check_config_a():
    performance = rows(RESULTS / "performance.csv")
    trials = rows(RESULTS / "development-trials.csv.gz")
    groups = {}
    for t in trials:
        groups.setdefault((float(t["damping"]), int(t["cells_per_visit"])), []).append(t)
    checked = 0
    for p in performance:
        key = (float(p["damping"]), int(p["cells_per_visit"]))
        column = f"{p['rule']} | {p['fit']}"
        truth = np.array([float(t["truth"]) for t in groups[key]])
        estimate = np.array([float(t[column]) for t in groups[key]])
        error = estimate - truth
        hits = int(np.sum(np.abs(error) >= REMOTE))
        assert hits == int(p["large_errors"]), (p, hits)
        assert np.isclose(np.mean(error**2), float(p["mse"]), rtol=1e-12, atol=0), p
        checked += 1
    archived = rows(PAPER / "schedule-benchmark" / "results" / "performance.csv")
    for a in archived:
        match = [p for p in performance if p["rule"] == a["rule"] and p["fit"] == "planning"
                 and float(p["damping"]) == float(a["damping"])
                 and int(p["cells_per_visit"]) == int(a["cells_per_visit"])]
        assert len(match) == 1, a
        assert int(match[0]["large_errors"]) == int(a["remote_errors"]), (a, match[0])
        assert np.isclose(float(match[0]["mse"]), float(a["mse"]), rtol=1e-10, atol=0), (a, match[0])
    print(f"Four-visit OU benchmark: {checked} performance rows recomputed from {len(trials)} trials; "
          f"{len(archived)} archived rows reproduced exactly.")


def check_floor():
    times = np.array([0, 1, 2, 3]) / 3
    for n in (400, 1600, 6400):
        q = cr.info_weights([n] * 4, cr.ou_radii(times, .18, .9))
        psi = cr.psi_curves(np.array([3 * np.pi]), times, q)[0]
        assert abs(psi) < 1e-8 * q.sum(), psi
        term = (WIDTH - 3 * np.pi) / (WIDTH / 2) * ndtr(0.0)
        assert np.isclose(term, .25)
        rp = cr.risk_proxy(times, q, WIDTH, REMOTE)
        assert rp["P_LE"] >= .25 - 1e-12 and rp["P_LE_interior"] >= .25 - 1e-12
    print("Equal spacing: exact alias at h = 3 pi contributes exactly 0.25 to the predicted large-error rate.")


def check_comparators():
    placements = [(a, b) for a in range(2, 21) for b in range(a + 2, 23)]
    lattice = lambda p: np.array([0, p[0], p[1], 24]) / 24
    peaks = {p: cr.unweighted_peak(lattice(p), REMOTE, WIDTH, 2049) for p in placements}
    best = min(peaks.values())
    assert sorted(p for p in placements if np.isclose(peaks[p], best, rtol=1e-9)) == [(4, 16), (8, 20)]
    pc = {p: cr.powerchord_score(lattice(p), .5, 4.0, 4001) for p in placements}
    top = max(pc.values())
    tied = sorted(p for p in placements if np.isclose(pc[p], top, rtol=1e-9))
    selected = rows(RESULTS / "selected-schedules.csv")
    chosen = {r["rule"]: r["schedule"] for r in selected if int(r["cells_per_visit"]) == 1600}
    assert chosen["PowerCHORD"] == f"({tied[0][0]},{tied[0][1]})", (chosen["PowerCHORD"], tied)
    assert chosen["Classical window"] == "(4,16)" and chosen["Classical mirror"] == "(8,20)"
    meta = json.loads((RESULTS / "selection-meta.json").read_text())
    x, _, _, _ = cr.saunders_optimal_base(4, .5, 4.0)
    assert np.isclose(x, meta["saunders_base"], rtol=1e-8)
    print(f"Comparators: unweighted window ties (4,16)/(8,20); PowerCHORD ties {tied}; "
          f"Saunders base {x:.4f} -> {chosen['Saunders geometric']}.")


def check_config_b():
    path = RESULTS / "config-b-performance.csv"
    if not path.exists():
        print("RPE1-calibrated benchmark results not found; skipped.")
        return
    performance = rows(path)
    trials = rows(RESULTS / "config-b-trials.csv.gz")
    for p in performance:
        sub = [t for t in trials if int(t["cells_per_visit"]) == int(p["cells_per_visit"])]
        truth = np.array([float(t["truth_deg_h"]) for t in sub])
        estimate = np.array([float(t[p["rule"]]) for t in sub])
        error = estimate - truth
        assert int(np.sum(np.abs(error) >= 30 - 1e-9)) == int(p["large_errors"]), p
        assert np.isclose(np.mean(error**2), float(p["mse_deg2_h2"]), rtol=1e-9), p
    print(f"RPE1-calibrated benchmark: {len(performance)} performance rows recomputed from {len(trials)} trials.")


def check_confirmatory():
    path = RESULTS / "confirm-performance.csv"
    if not path.exists():
        print("Confirmatory results not found; skipped.")
        return
    performance = rows(path)
    trials = rows(RESULTS / "confirm-trials.csv.gz")
    groups = {}
    for t in trials:
        groups.setdefault((float(t["damping"]), int(t["cells_per_visit"])), []).append(t)
    for p in performance:
        sub = groups[float(p["damping"]), int(p["cells_per_visit"])]
        error = np.array([float(t[p["rule"]]) - float(t["truth"]) for t in sub])
        assert int(np.sum(np.abs(error) >= REMOTE)) == int(p["large_errors"]), p
        assert np.isclose(np.mean(error**2), float(p["mse"]), rtol=1e-12), p
    # The confirmatory draws are independent of the primary draws.
    primary = rows(RESULTS / "development-trials.csv.gz")
    assert primary[0]["truth"] != trials[0]["truth"]
    print(f"Confirmatory: {len(performance)} performance rows recomputed from {len(trials)} trials.")
    perf_b = RESULTS / "confirm-config-b-performance.csv"
    if perf_b.exists():
        performance = rows(perf_b)
        trials = rows(RESULTS / "confirm-b" / "config-b-trials.csv.gz")
        for p in performance:
            sub = [t for t in trials if int(t["cells_per_visit"]) == int(p["cells_per_visit"])]
            error = np.array([float(t[p["rule"]]) - float(t["truth_deg_h"]) for t in sub])
            assert int(np.sum(np.abs(error) >= 30 - 1e-9)) == int(p["large_errors"]), p
            assert np.isclose(np.mean(error**2), float(p["mse_deg2_h2"]), rtol=1e-9), p
        print(f"Confirmatory RPE1-calibrated benchmark: {len(performance)} rows recomputed.")


if __name__ == "__main__":
    check_config_a()
    check_floor()
    check_comparators()
    check_config_b()
    check_confirmatory()
    print("All checks passed.")
