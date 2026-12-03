"""Check the saved trial summaries and the phase-profiled likelihood numerically."""
import csv
import gzip
from pathlib import Path

import benchmark as bm
import numpy as np


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def check_likelihood():
    rng = np.random.default_rng(671)
    t = np.array([0., 1 / 3, 1 / 2, 1.])
    r = bm.EPSILON * np.exp(-2 * bm.DESIGN_DAMPING * t)
    cells = rng.normal(size=(4, 100, 2))
    s = np.transpose(cells, (0, 2, 1)) @ cells / 100
    z = (s[:, 0, 0] - s[:, 1, 1]) / 2 + 1j * s[:, 0, 1]
    calculated = []
    direct = []
    for rate in np.linspace(-bm.LIMIT, bm.LIMIT, 33):
        h = np.dot(z * r / (1 - r**2), np.exp(-2j * rate * t))
        phase = np.angle(h) / 2
        angle = 2 * (phase + rate * t)
        matrices = np.array([[[1+rk*np.cos(a), rk*np.sin(a)],
                              [rk*np.sin(a), 1-rk*np.cos(a)]] for rk, a in zip(r, angle)])
        direct.append(-50 * (np.linalg.slogdet(matrices)[1].sum() +
                             np.trace(np.linalg.solve(matrices, s), axis1=1, axis2=2).sum()))
        calculated.append(100 * abs(h))
    assert np.allclose(np.diff(direct), np.diff(calculated), rtol=1e-10, atol=1e-11)

    group = rng.standard_normal((100, 4)) + 1j * rng.standard_normal((100, 4))
    fast = bm.rates_from_likelihood(group, t)
    grid = np.linspace(-bm.LIMIT, bm.LIMIT, 32769)
    vals = np.abs((group * (r / (1-r**2))) @ np.exp(-2j * t[:, None] * grid))
    dense = grid[np.argmax(vals, axis=1)]
    assert np.max(abs(fast - dense)) < 2 * (grid[1] - grid[0])
    return np.max(abs(fast - dense))


def check_saved(folder):
    scores = read(folder / "performance.csv")
    trial_count = 0
    flags = {}
    with gzip.open(folder / "trials.csv.gz", "rt", newline="") as stream:
        table = list(csv.DictReader(stream))
    for s in scores:
        rows = [r for r in table if r["damping"] == s["damping"] and
                r["cells_per_visit"] == s["cells_per_visit"]]
        err = np.array([float(r[s["rule"]]) - float(r["truth"]) for r in rows])
        remote = np.abs(err) >= bm.REMOTE
        flags[s["damping"], s["cells_per_visit"], s["rule"]] = remote
        assert len(rows) == int(s["trials"])
        assert remote.sum() == int(s["remote_errors"])
        assert np.isclose(np.mean(err**2), float(s["mse"]))
        trial_count += len(rows)
    comparisons = read(folder / "paired-comparisons.csv")
    expected = {key for key in flags if key[2] != "PPS"}
    for row in comparisons:
        damping, budget = row["damping"], row["cells_per_visit"]
        key = damping, budget, row["comparator"]
        expected.remove(key)
        pps = flags[damping, budget, "PPS"]
        comparator = flags[key]
        assert np.count_nonzero(pps & ~comparator) == int(row["only_pps_failed"])
        assert np.count_nonzero(comparator & ~pps) == int(row["only_comparator_failed"])
        difference = pps.astype(int) - comparator
        assert np.isclose(difference.mean(), float(row["difference_pps_minus_comparator"]))
        assert np.isclose(difference.std(ddof=1) / np.sqrt(len(difference)), float(row["paired_mcse"]))
    assert not expected
    assert all(r["Weighted window"] == r["PPS"] for r in table)
    return len(table), trial_count


if __name__ == "__main__":
    difference = check_likelihood()
    trials, decisions = check_saved(Path(__file__).resolve().parent / "results")
    print(f"{trials} trials and {decisions} decisions checked; dense-grid difference {difference:.6g} rad/time")
