"""Named-rival planning on the hashed SCN pilot, followed by held-out cell replays."""
from functools import lru_cache
import sys

import numpy as np
import pandas as pd

from design_menu import (HERE, PAPER, best, choose, forecast_joint_success, geometry_scores,
                         menu, paired_row, pilot_arc_draws, serialize)
sys.path.insert(0, str(PAPER/"extended-analyses"/"scn"))
import whole_domain as wd

cm = wd.cm
TIMES = wd.TIMES
METRICS = ("reference", "named", "localized_4", "localized_2", "named_and_localized_4")


def plan(z, times, mask, budget, seed=919031):
    centre, weights, angles, rate = wd.pilots(z, times, mask)
    original, _ = wd.plan(weights)
    old = original["PPS"][0]
    eta = wd.tolerance(angles, rate, old)
    models = [cm.mean_stats(z[mask & (times==t)], centre) for t in TIMES]
    visits, counts = menu(wd.TRIPLES, budget)
    pilot = pilot_arc_draws([m["M"] for m in models], [m["cov"] for m in models],
                            np.unique(counts), 1024, [seed, budget])
    np.testing.assert_allclose(4*pilot.information, weights)
    power = forecast_joint_success(pilot, TIMES, visits, counts, wd.TRUTH, wd.RIVALS, 360., eta)
    combined = forecast_joint_success(pilot, TIMES, visits, counts, wd.TRUTH, wd.RIVALS, 360., eta,
                                      domain=wd.DOMAIN, confinement=(wd.V0-4, wd.V0+4))
    scores = geometry_scores(TIMES, visits, counts, weights, wd.RIVALS-wd.V0, 360.)
    sampling_times = TIMES[visits]
    equal = np.ptp(counts, axis=1)==0
    selected = choose(power, scores, counts, (sampling_times==old).all(axis=1))
    for name, key in (("Named-rival PPS, equal counts","PPS"), ("Weighted window, equal counts","normalized"),
                      ("Best equal spacing","regular"), ("Broad-band PPS, equal counts","band")):
        sel = (sampling_times==original[key][0]).all(axis=1)
        selected[name] = best(power, equal & sel)
    # Include the broad-band visit restriction and also permit the
    # analytic scores to optimize counts on the combined objective's gap range.
    both_gaps = np.unique(np.r_[wd.RIVALS-wd.V0, np.arange(4., 22.601, .05)])
    band = np.empty(len(visits))
    norm = np.empty(len(visits))
    for start in range(0, len(visits), 256):
        sl = slice(start, start+256)
        band[sl], norm[sl], _ = geometry_scores(TIMES, visits[sl], counts[sl], weights, both_gaps, 360.)
    restricted = (sampling_times==original["band"][0]).all(axis=1)
    wide = {"Combined forecast":best(combined, tie=band),
            "Combined forecast, equal counts":best(combined, equal, band),
            "Combined forecast, restricted times":best(combined, restricted, band),
            "Combined analytic PPS":best(band), "Combined weighted window":best(norm)}
    plans = {rule:(tuple(sampling_times[idx]), tuple(counts[idx]), power[idx]) for rule,idx in selected.items()}
    plans.update({rule:(tuple(sampling_times[idx]), tuple(counts[idx]), combined[idx]) for rule,idx in wide.items()})
    return centre, eta, plans


def replay(z, times, heldout, centre, eta, plans, budget):
    # The same permutation for every allocation at a collection. Its prefix
    # reproduces the archived equal-count draws including their between-rule pairing.
    base = wd.BUDGETS.index(budget//3)

    @lru_cache(maxsize=None)
    def permutation(t):
        pool = z[heldout & (times==t)]
        rng = np.random.default_rng(cm.seed(2, 0, list(TIMES).index(t), base))
        return pool, rng.permuted(np.tile(np.arange(len(pool)), (wd.R, 1)), axis=1)

    @lru_cache(maxsize=None)
    def arc(t, n):
        pool, order = permutation(t)
        if n > len(pool):
            raise ValueError("Insufficient unique held-out neurons at this visit.")
        m, v = wd.designs.statistic("mean", pool[order[:, :n]], centre)
        return cm.cone_arcs(m, v, n, cm.ALPHA/3, 2*np.pi)

    @lru_cache(maxsize=None)
    def events(sched, counts):
        arcs = {t:arc(t, n) for t,n in zip(sched, counts)}
        ratios, flags, _ = wd.evaluate(arcs, sched, eta)
        flags["named_and_localized_4"] = flags["named"] & flags["localized_4"]
        return flags, ratios

    return {rule:events(sched, counts) for rule, (sched, counts, _) in plans.items()}


def main():
    cells = pd.read_csv(cm.DERIVED/"scn-plane-neuron.csv.gz")
    times = cells.time.to_numpy()
    pilot = (cells.part=="pilot").to_numpy()
    heldout = (cells.part=="destructive").to_numpy()
    assert np.all(pilot ^ heldout) and (pilot.sum(), heldout.sum()) == (3038, 11602)
    z = cells.dyn_re.to_numpy() + 1j*cells.dyn_im.to_numpy()
    archived = pd.read_csv(wd.HERE/"whole_domain.csv").query("regime=='common_pps'").set_index(["n_each", "rule"])
    records, pairs = [], []
    for budget in (300, 600):
        centre, eta, plans = plan(z, times, pilot, budget)
        results = replay(z, times, heldout, centre, eta, plans, budget)
        for rule, (sched, counts, pred) in plans.items():
            flags, measures = results[rule]
            entry = dict(rule=rule, budget=budget, circadian_times=serialize(sched),
                         cell_counts=serialize(counts), pilot_neurons=pilot.sum(), replays=wd.R,
                         tolerance_deg=eta, forecast=pred, median_components=measures["median_branches"],
                         median_width=measures["median_total_width"])
            for key in METRICS:
                entry[key] = flags[key].mean()
                for target in ("Joint forecast", "Combined forecast", "Combined forecast, equal counts"):
                    if rule != target:
                        pairs.append(dict(budget=budget, target=target, comparator=rule, endpoint=key,
                            **paired_row(results[target][0][key], flags[key])))
            records.append(entry)
        for name, key in (("Named-rival PPS, equal counts","PPS"), ("Weighted window, equal counts","normalized"),
                          ("Best equal spacing","regular"),("Broad-band PPS, equal counts","band")):
            row = archived.loc[(budget//3, key)]
            for metric in METRICS[:-1]:
                assert results[name][0][metric].sum() == row[metric+"_n"]
        print("SCN", budget, flush=True)
    pd.DataFrame(records).to_csv(HERE/"scn-designs.csv", index=False, float_format="%.10g")
    pd.DataFrame(pairs).to_csv(HERE/"scn-pairs.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
