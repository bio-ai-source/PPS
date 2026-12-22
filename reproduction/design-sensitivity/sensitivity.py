"""Separate schedule choice from likelihood weighting in the four-visit benchmark."""

import argparse
import csv
import gzip
import itertools
import os
import sys
from pathlib import Path

for thread_option in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[thread_option] = "1"

import numpy as np

PAPER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER / "schedule-benchmark"))
import benchmark as bm

N = 1600
PLANS = tuple(bm.DAMPINGS)
SWEEP = tuple(i / 100 for i in range(35, 161, 5))
RULES = ("Weighted window", "PPS")
CLASSICAL = {"Classical window": (4, 16), "Classical mirror": (8, 20)}


def visit_times(ticks):
    return np.array([0, *ticks, 24]) / 24


def envelope(times, damping):
    return bm.EPSILON * np.exp(-2 * damping * times)


def rank_designs():
    candidates, selected_rows, schedules = [], [], {}
    for damping in SWEEP:
        scored = {}
        for first in range(2, 21):
            for second in range(first + 2, 23):
                ticks = (first, second)
                times = visit_times(ticks)
                r = envelope(times, damping)
                weights = 4 * N * r**2 / (1 - r**2)
                window, gap = bm.peak_window(times, weights)
                deficit = max(0., 1 - window)
                scored[ticks] = {
                    "Weighted window": deficit,
                    "PPS": weights.sum() * deficit / 4
                }
                candidates.append(dict(planning_damping=damping, first_tick=first,
                    second_tick=second, total_information=weights.sum(),
                    normalized_deficit=deficit, min_remote_KL=scored[ticks]["PPS"],
                    worst_gap=gap))
        assert len(scored) == 190
        for rule in RULES:
            best = max(row[rule] for row in scored.values())
            winners = [ticks for ticks, row in scored.items()
                       if np.isclose(row[rule], best, rtol=1e-11, atol=1e-12)]
            ticks = min(winners)
            schedules[damping, rule] = ticks
            selected_rows.append(dict(planning_damping=damping, rule=rule,
                first_tick=ticks[0], second_tick=ticks[1], tied_winners=len(winners),
                normalized_deficit=scored[ticks]["Weighted window"],
                min_remote_KL=scored[ticks]["PPS"]))
    assert schedules[bm.DESIGN_DAMPING, "PPS"] == (8, 12)
    return candidates, selected_rows, schedules


def fit_for_envelope(observed, times, damping):
    # Reuse the benchmark grid, tie handling and quadratic refinement. The
    # baseline function multiplies each moment by the nominal likelihood weight.
    if damping == bm.DESIGN_DAMPING:
        return bm.rates_from_likelihood(observed, times)
    r0 = envelope(times, bm.DESIGN_DAMPING)
    r = envelope(times, damping)
    nominal = r0 / (1 - r0**2)
    desired = r / (1 - r**2)
    return bm.rates_from_likelihood(observed * (desired / nominal), times)


def simulate(true_damping, seed, schedules, writer):
    rng = np.random.default_rng(seed)
    truth = rng.uniform(-bm.LIMIT, bm.LIMIT, bm.REPS)
    phase = rng.uniform(0, np.pi, bm.REPS)
    u = np.sqrt(rng.chisquare(N, size=(bm.REPS, 4)))
    v = rng.standard_normal((bm.REPS, 4))
    w = rng.chisquare(N - 1, size=(bm.REPS, 4))
    fitted = {}
    performance = []
    selected = {schedules[damping, rule] for damping in PLANS for rule in RULES}
    for ticks in sorted(selected | set(CLASSICAL.values())):
        times = visit_times(ticks)
        r = envelope(times, true_damping)
        observed = (((1 + r) * u**2 - (1 - r) * (v**2 + w)) / 2
                    + 1j * np.sqrt(1 - r**2) * u * v) / N
        observed *= np.exp(2j * (phase[:, None] + truth[:, None] * times))
        for fit in PLANS:
            estimate = fit_for_envelope(observed, times, fit)
            error = estimate - truth
            failed = (np.abs(error) >= bm.REMOTE).astype(int)
            fitted[ticks, fit] = failed
            count = int(failed.sum())
            lo, hi = bm.wilson(count, bm.REPS)
            performance.append(dict(true_damping=true_damping, first_tick=ticks[0],
                second_tick=ticks[1], fit_damping=fit, trials=bm.REPS, remote_errors=count,
                remote_rate=failed.mean(), wilson_low=lo, wilson_high=hi, mse=np.mean(error**2)))
            writer.writerows((true_damping, i, ticks[0], ticks[1], fit, truth[i], estimate[i])
                             for i in range(bm.REPS))
    return fitted, performance


def paired(true_damping, label, left, right, fits):
    a, b = fits[left], fits[right]
    change = a - b
    se = change.std(ddof=1) / np.sqrt(len(a))
    return dict(true_damping=true_damping, contrast=label,
        left_first_tick=left[0][0], left_second_tick=left[0][1], left_fit=left[1],
        right_first_tick=right[0][0], right_second_tick=right[0][1], right_fit=right[1],
        left_only_errors=int(np.sum((a == 1) & (b == 0))),
        right_only_errors=int(np.sum((a == 0) & (b == 1))),
        risk_difference=change.mean(), paired_mcse=se)


def contrasts(damping, fits, schedules):
    base = bm.DESIGN_DAMPING
    current = schedules[base, "PPS"]
    oracle = schedules[damping, "PPS"]
    classical = CLASSICAL["Classical window"]
    weighted = schedules[damping, "Weighted window"]
    return [paired(damping, name, left, right, fits) for name, left, right in [
        ("Nominal PPS minus earlier classical (nominal fit)", (current, base), (classical, base)),
        ("Nominal PPS minus earlier classical (oracle fit)", (current, damping), (classical, damping)),
        ("Oracle PPS minus earlier classical (oracle fit)", (oracle, damping), (classical, damping)),
        ("Update PPS design only (nominal fit)", (oracle, base), (current, base)),
        ("Update PPS fit only (nominal design)", (current, damping), (current, base)),
        ("Update PPS design only (oracle fit)", (oracle, damping), (current, damping)),
        ("Update PPS fit only (oracle design)", (oracle, damping), (oracle, base)),
        ("Oracle PPS minus oracle weighted window (oracle fit)", (oracle, damping), (weighted, damping)),
    ]]


def check_nominal(performance, schedules):
    with (PAPER / "schedule-benchmark/results/performance.csv").open() as source:
        rows = [r for r in csv.DictReader(source)
                if int(r["cells_per_visit"]) == N and r["rule"] in (*CLASSICAL, *RULES)]
    assert len(rows) == len(PLANS) * (len(CLASSICAL) + len(RULES))
    for r in rows:
        key = r["rule"]
        ticks = CLASSICAL[key] if key in CLASSICAL else schedules[bm.DESIGN_DAMPING, key]
        match, = [p for p in performance if (p["first_tick"], p["second_tick"]) == ticks
                  and p["true_damping"] == float(r["damping"]) and p["fit_damping"] == bm.DESIGN_DAMPING]
        assert match["remote_errors"] == int(r["remote_errors"])
        assert np.isclose(match["mse"], float(r["mse"]), rtol=1e-10, atol=1e-12)


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    candidates, selected_rows, schedules = rank_designs()
    aggregate, paired_rows = [], []
    seeds = np.random.SeedSequence(bm.SEED).spawn(len(PLANS) * len(bm.BUDGETS))
    with gzip.open(out / "trials.csv.gz", "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("true_damping", "replicate", "first_tick", "second_tick",
                         "fit_damping", "truth", "fitted_rate"))
        for ix, (damping, budget) in enumerate(itertools.product(PLANS, bm.BUDGETS)):
            if budget == N:
                fits, rows = simulate(damping, seeds[ix], schedules, writer)
                aggregate.extend(rows)
                paired_rows.extend(contrasts(damping, fits, schedules))
    check_nominal(aggregate, schedules)
    for name, rows in [("candidate-scores", candidates), ("selected-schedules", selected_rows),
                       ("performance", aggregate), ("paired-contrasts", paired_rows)]:
        bm.save_rows(out / (name + ".csv"), rows)
    print(f"Checked nominal counts and MSEs against the source benchmark. "
          f"{len(candidates)} candidate evaluations, {len(aggregate)} fitted settings.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    main(parser.parse_args().output)
