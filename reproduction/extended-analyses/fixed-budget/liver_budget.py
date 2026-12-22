"""Fixed-budget design transfer between distinct mice in the entrained liver atlas."""
from functools import lru_cache
from itertools import product
import sys

import numpy as np
import pandas as pd

from design_menu import (HERE, PAPER, best, forecast_joint_success, geometry_scores, menu,
                         pilot_arc_draws, serialize)
sys.path.insert(0, str(PAPER / "extended-analyses/liver"))
import evaluate_liver as lv

cm = lv.cm
# Four common endpoints are evaluated for each allocation and held-out mouse tuple.
OUTCOMES = ["heldout_reference", "joint_exclude_four", "joint_exclude_distant",
            "retain_and_exclude_exact_alias"]


def draws_by_mouse(groups, masks):
    """Keep all original prefixes and extend them with unused cells in random order."""
    rng = np.random.default_rng(6145197)
    samples = {}
    for j, m in enumerate(m for g in groups for m in g):
        size = int(masks[m].sum())
        for n in lv.BUDGETS:
            archived = np.stack([rng.choice(size, n, replace=False) for _ in range(lv.R)])
            if n not in (100, 200):
                continue
            extra = np.random.default_rng([312456, j, n])
            need = 3 * n * 9 // 15 - n
            tail = np.stack([extra.choice(np.setdiff1d(np.arange(size), row), need, replace=False)
                             for row in archived])
            samples[m, 3 * n] = np.column_stack((archived, tail))
    return samples


def main():
    cells = pd.read_csv(lv.HERE / "liver-clock-cells.csv.gz")
    labels = cells.mouse.to_numpy()
    groups = [sorted(g.mouse.unique()) for _, g in cells.groupby("zt", sort=True)]
    masks = {m: labels == m for g in groups for m in g}
    samples = draws_by_mouse(groups, masks)
    expr, depth = cm.log_expression(cells, cm.CLOCK_MOUSE)
    records, animal_records = [], []
    for fold, train in enumerate(product(*groups), 1):
        trainmask = np.isin(labels, train)
        remaining = [[m for m in group if m not in train] for group in groups]
        plane = cm.Plane(expr[trainmask], depth[trainmask], cm.CLOCK_MOUSE, cm.CANONICAL_MOUSE)
        z = plane.project(expr, depth)
        centroids = np.array([z[masks[m]].mean() for m in train])
        centre = centroids.mean()
        all_cells = z - centre
        models = [cm.mean_stats(all_cells[masks[m]], 0.) for m in train]
        angles = np.angle([m["M"] for m in models], deg=True)
        eta = cm.required_tolerance(angles, lv.TIMES, 15., 360.)
        readout = "Clock plane"
        for budget in (300, 600):
            visits, counts = menu(lv.SCHEDULES, budget)
            equal = np.ptp(counts, axis=1) == 0
            bank = pilot_arc_draws([m["M"] for m in models], [m["cov"] for m in models],
                                   np.unique(counts), 1024, [521993, fold, budget])
            rivals = lv.RATES[[1, 4]]
            pred = forecast_joint_success(bank, lv.TIMES, visits, counts, 15., rivals, 360., eta)
            pps, window, fisher = geometry_scores(lv.TIMES, visits, counts, 4 * bank.information,
                                                  rivals - 15., 360.)
            indices = {
                "Distant forecast": best(pred, tie=pps),
                "Distant analytic PPS": best(pps),
                "Distant weighted window": best(window),
                "Local Fisher": best(fisher),
            }
            for name, idx in (("Equal-count PPS", (0, 2, 3)), ("Regular early", (0, 1, 2)),
                              ("Regular late", (1, 2, 3))):
                indices[name] = best(np.ones(len(visits)), equal & (visits == idx).all(axis=1))

            @lru_cache(maxsize=None)
            def arc(mouse, n):
                pool = all_cells[masks[mouse]]
                idx = samples[mouse, budget][:, :n]
                moment, cov = lv.statistic("mean", pool[idx], 0.)
                return cm.cone_arcs(moment, cov, n, .05 / 3, 2 * np.pi)

            @lru_cache(maxsize=None)
            def evaluate(idx, allowance):
                times = lv.TIMES[visits[idx]]
                result = {}
                for animals in product(*[remaining[i] for i in visits[idx]]):
                    assert set(animals).isdisjoint(train)
                    arcs = [arc(m, n) for m, n in zip(animals, counts[idx])]
                    c, w = map(np.column_stack, zip(*arcs))
                    ok = cm.accepts(c, np.minimum(np.pi, w + np.deg2rad(allowance)),
                                    times, np.deg2rad(lv.RATES), 2 * np.pi)
                    np.testing.assert_array_equal(ok[:, 0], ok[:, -1])
                    keep = ok[:, 0]
                    result[animals] = [keep.mean(), (keep & ~ok[:, 1:5].any(axis=1)).mean(),
                                       (keep & ~ok[:, 1] & ~ok[:, 4]).mean(), (keep & ~ok[:, -1]).mean()]
                return result

            for name, idx in indices.items():
                outcomes = evaluate(idx, eta)
                common = dict(fold=fold, training_mice=" ".join(train), readout=readout, rule=name,
                              budget=budget, zt=serialize(lv.TIMES[visits[idx]]), cell_counts=serialize(counts[idx]),
                              tolerance_deg=eta, replays_per_tuple=lv.R, test_tuples=len(outcomes))
                records.append(dict(**common, **dict(zip(OUTCOMES, np.mean(list(outcomes.values()), axis=0), strict=True))))
                for animals, values in outcomes.items():
                    animal_records.append(dict(**common, test_mice=" ".join(animals), **dict(zip(OUTCOMES, values, strict=True))))
    frame = pd.DataFrame(records)
    original = pd.read_csv(lv.HERE / "liver-folds.csv.gz").query("rule=='PPS' and tolerance=='pilot_four_time'")
    original["budget"] = original.n_cells * 3
    replayed = frame.query("readout=='Clock plane' and rule=='Equal-count PPS'").merge(
        original, on=["fold", "budget"], suffixes=("", "_archived"), validate="one_to_one")
    assert len(replayed) == 72
    np.testing.assert_allclose(replayed[OUTCOMES],
                               replayed[[key + "_archived" for key in OUTCOMES]], atol=1e-9)
    frame.to_csv(HERE / "liver-folds.csv", index=False, float_format="%.10g")
    pd.DataFrame(animal_records).to_csv(HERE / "liver-animals.csv.gz", index=False, float_format="%.10g",
                                        compression={"method": "gzip", "mtime": 0})
    print("Liver: all 36 animal holdouts and equal-count-schedule comparisons verified.")


if __name__ == "__main__":
    main()
