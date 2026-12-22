"""Held-out-acquisition and held-out-series RPE1 replay; run from any directory."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from design_menu import (HERE, PAPER, best, choose, forecast_joint_success, geometry_scores,
                         menu, paired_row, pilot_arc_draws, serialize)
sys.path.insert(0, str(PAPER/"pilot-light"))
import ladder
from prospective_prediction import FRACTIONS, MIDDLE, Pilot, TRIALS
sys.path.insert(0, str(PAPER/"extended-analyses"/"rpe"))
from rpe_replay import intervals

cm = ladder.cm
TRIPLES = np.asarray([(0, m, 72) for m in MIDDLE])
SERIES = (cm.ACQUISITIONS[:4], cm.ACQUISITIONS[4:])
RPE_BUDGETS = (90, 150)
METRICS = ("retention", "joint", "localized10")


def train_indices(fold, split):
    name = cm.ACQUISITIONS[fold]
    excluded = (name,) if split == "acquisition" else next(s for s in SERIES if name in s)
    return [j for j, a in enumerate(cm.ACQUISITIONS) if a not in excluded]


def training_data(origin, budget):
    sizes = np.unique(menu(TRIPLES, budget)[1])
    pilots, forecasts, residuals = [], [], []
    for j, group in enumerate(cm.ACQUISITIONS):
        track = cm.population(group)
        z = cm.complex_matrix(track, sorted(track), 79)
        pilot = Pilot(z, origin)
        pilots.append(pilot)
        residuals.append(pilot.angle - pilot.intercept - pilot.slope*cm.TIMES)
        forecasts.append(pilot_arc_draws(pilot.moment, pilot.cell_cov, sizes, 256,
                                         [313078, j, origin, budget]))
    return pilots, forecasts, np.asarray(residuals)


def plan(pilots, forecasts, residuals, training, origin, budget, shape, historical=None):
    visits, counts = menu(TRIPLES, budget)
    correction = np.mean(residuals[training], axis=0) if shape else np.zeros(73)
    # Only deviations around the shared nonlinear shape consume tolerance.
    tolerance = {m: max(cm.required_tolerance(pilots[j].angle-correction, (0,m,72),
                        pilots[j].slope) for j in training) for m in MIDDLE}
    tol = np.array([tolerance[m] for m in visits[:, 1]])
    power = np.zeros(len(visits))
    for j in training:
        rate = pilots[j].slope
        power += forecast_joint_success(forecasts[j], cm.TIMES, visits, counts, rate,
                         rate + np.array([-60., 60.]), 180., tol, correction) / len(training)
    info = 4 * np.mean([forecasts[j].information for j in training], axis=0)
    scores = geometry_scores(cm.TIMES, visits, counts, info, [60.], 180.)
    equal = np.ptp(counts, axis=1) == 0
    quarter = np.isin(visits[:, 1], (18, 54))
    selected = choose(power, scores, counts, quarter)
    selected["Quarter, history-selected"] = best(power, equal & quarter, scores[0])
    for label, m in (("Equal spacing",36), ("Shifted",31), ("Early quarter",18), ("Late quarter",54)):
        selected[label] = best(power, equal & (visits[:,1] == m))
    if historical is not None:
        selected["Historical, equal counts"] = best(power, equal & (visits[:,1] == historical))
    plans = {name: (int(visits[idx, 1]), tuple(map(int, counts[idx])), power[idx])
             for name, idx in selected.items()}
    # A simple rule gives half the budget to the middle visit without any planning.
    mid = budget//2
    first = (budget-mid+1)//2
    for label, m in (("Early quarter, middle-heavy",18), ("Late quarter, middle-heavy",54)):
        plans[label] = (m, (first, mid, budget-mid-first), np.nan)
    return plans, tolerance, correction


def evaluate(group, origin, budget, plans, tolerance, correction):
    j = cm.ACQUISITIONS.index(group)
    tracks = cm.population(group)
    _, gold_ids, test_ids = cm.split(sorted(tracks), FRACTIONS)
    gold = cm.dense_line(cm.complex_matrix(tracks, gold_ids, 79), origin)["slope"]
    z = cm.complex_matrix(tracks, test_ids, 79)
    n = budget//3
    draws = cm.destructive_draws(np.random.default_rng(cm.seed(3, j, origin, n, 1)),
                                  len(z), TRIALS, n).reshape(TRIALS, budget)
    if not np.all(np.diff(np.sort(draws, axis=1),axis=1) > 0):
        raise ValueError("A replay reused a track.")

    @lru_cache(maxsize=None)
    def arc(frame, start, end):
        return cm.wald_arcs(z[draws[:, start:end], origin+frame])

    @lru_cache(maxsize=None)
    def events(m, allocation):
        frames = [0, m, 72]
        edges = np.r_[0, np.cumsum(allocation)]
        pair = [arc(f, a, b) for f, a, b in zip(frames, edges[:-1], edges[1:])]
        centres, widths = map(np.column_stack, zip(*pair))
        centres -= np.deg2rad(correction[frames])
        basic = cm.evaluate(centres, widths, frames, gold, tolerance[m])
        # Enumerate the complete continuous union, not a finite rate grid.
        rad = np.minimum(np.pi/2, widths+np.deg2rad(tolerance[m]))
        full = intervals(centres, rad, frames, gold)
        np.testing.assert_array_equal(basic[:, [0, 3]], full[:, :2])
        return full[:, [0, 1, 6]].astype(bool)

    return {label: events(m, counts) for label, (m, counts, _) in plans.items()}, gold


def main():
    original = pd.read_csv(PAPER/"pilot-light/results/ladder-rules.csv", dtype={"acquisition":str})
    original = original.query("n==50 and tolerance=='historical' and rule=='historical'").set_index(
        ["acquisition", "origin"])
    baseline = pd.read_csv(PAPER/"extended-analyses/rpe/rpe-whole-sets.csv", dtype={"acquisition":str})
    baseline = baseline.set_index(["acquisition", "start_min", "total_target_cells", "rule"])
    records, contrasts = [], []
    for origin in cm.ORIGINS:
        for budget in RPE_BUDGETS:
            pilots, forecasts, residuals = training_data(origin, budget)
            for split in (("acquisition", "series") if budget==150 else ("acquisition",)):
                for shape in (False, True):
                    trained = {}
                    for fold, group in enumerate(cm.ACQUISITIONS):
                        train = tuple(train_indices(fold, split))
                        historical = (int(original.loc[(group, origin), "middle_frames"])
                                      if split=="acquisition" and budget==150 else None)
                        key = (train, historical)
                        if key not in trained:
                            trained[key] = plan(pilots, forecasts, residuals, list(train), origin,
                                                budget, shape, historical)
                        plans, tolerance, correction = trained[key]
                        events, gold = evaluate(group, origin, budget, plans, tolerance, correction)
                        shared = dict(acquisition=group, training=" ".join(cm.ACQUISITIONS[j] for j in train),
                                      split=split, start_min=5*origin, budget=budget, shape=int(shape), replays=TRIALS)
                        for name, e in events.items():
                            m, counts, pred = plans[name]
                            row = dict(**shared, rule=name, middle_frame=m, cell_counts=serialize(counts),
                                       tolerance_deg=tolerance[m], reference_deg_h=gold, forecast=pred)
                            row.update(zip(METRICS, e.mean(axis=0)))
                            records.append(row)
                            if name != "Joint forecast":
                                for i, metric in enumerate(METRICS):
                                    contrasts.append(dict(**shared, comparator=name, endpoint=metric,
                                        **paired_row(events["Joint forecast"][:,i], e[:,i])))
                        if not shape and split=="acquisition":
                            for name, old in (("Early quarter","quarter-early"),("Late quarter","quarter-late"),
                                              ("Equal spacing","equal"),("Historical, equal counts","historical")):
                                if name not in events: continue
                                row = baseline.loc[(group, 5*origin, budget, old)]
                                np.testing.assert_allclose(events[name].mean(axis=0),
                                    row[["retention","joint_dual_alias","joint_within_10"]].to_numpy(float),atol=1e-9)
                    print("RPE1", origin, budget, split, int(shape), flush=True)
    pd.DataFrame(records).to_csv(HERE/"rpe-folds.csv", index=False, float_format="%.10g")
    pd.DataFrame(contrasts).to_csv(HERE/"rpe-pairs.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
