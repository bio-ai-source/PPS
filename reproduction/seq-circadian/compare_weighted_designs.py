"""Compare five SCN design rules at the primary pilot and replay budget.

Run from the reproduction directory: python seq-circadian/compare_weighted_designs.py
"""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm
import designs


def pilot_info(cells):
    """Recompute the 20% pilot information as in designs.main, before replay."""
    pilot = cells.loc[cells.part == "pilot"]
    times = cm.SCN_TIMES
    z = pilot.dyn_re.to_numpy() + 1j * pilot.dyn_im.to_numpy()
    groups = [z[pilot.time.to_numpy() == t] for t in times]
    centre = np.mean([g.mean() for g in groups])
    information = [cm.mean_stats(g, centre)["p_cell"] for g in groups]
    return centre, pd.DataFrame({"time": times, "n_pilot": [len(g) for g in groups],
                                 "p_cell": information})


def design_table(profile):
    """Rank every schedule using pilot information and the prespecified rates only."""
    spec = designs.SIGNALS["mean"]
    gaps = np.array(list(spec["rivals"].values())) - np.mean(spec["truth"])
    w = profile.set_index("time").p_cell
    rows = []
    for k in (2, 3, 4):
        for times in combinations(cm.SCN_TIMES, k):
            t = np.array(times)
            weights = w.loc[list(times)].to_numpy()
            sep = cm.psi_profile(gaps, t-t[0], weights, 1)
            blind = cm.psi_profile(gaps, t-t[0], np.ones(k), 1)
            total = weights.sum()
            rows.append({"schedule": "-".join(map(str, times)), "K":k,
                         "absolute": sep.min(), "far":sep[[0,3]].min(), "near":sep[[1,2]].min(),
                         "normalized": 2*sep.min()/total, "flat":2*blind.min()/k,
                         "local":np.sum(weights*(t-np.average(t,weights=weights))**2),
                         "total":total})
    return pd.DataFrame(rows)


def choose(designs_table):
    names = {"absolute":"Absolute weighted separation", "normalized":"Normalized weighted window",
             "flat":"Normalized unweighted window", "local":"Weighted local slope information",
             "total":"Total information"}
    groups = []
    for _, group in designs_table.groupby("K"):
        for metric, label in names.items():
            best = group[metric].max()
            tied = abs(group[metric]-best) <= 1e-10*max(1., abs(best))
            selected = group[tied].copy()
            selected["rule"] = label
            selected["winning_score"] = best
            selected["ties"] = tied.sum()
            selected["gap_to_next_distinct"] = best - group.loc[~tied, metric].max()
            groups.append(selected)
    return pd.concat(groups, ignore_index=True)


def schedule_events(centres, arcs, sched, tol):
    """Joint truth retention + four exclusions for each of the paired replay draws."""
    spec = designs.SIGNALS["mean"]
    truth = np.deg2rad(np.linspace(*spec["truth"], designs.TRUTH_POINTS))
    rivals = np.deg2rad(list(spec["rivals"].values()))
    rates = np.r_[truth, rivals]
    t = np.array(sched) - sched[0]
    circle = spec["period"]
    centre = np.column_stack([centres[x] for x in sched])
    width = np.column_stack([arcs[x] for x in sched])
    acc = cm.accepts(centre, np.minimum(circle/2, width + np.deg2rad(tol)), t, rates, circle)
    return np.any(acc[:, :len(truth)],axis=1) & ~np.any(acc[:, len(truth):],axis=1)


def main():
    cells = pd.read_csv(cm.DERIVED / "scn-plane-neuron.csv.gz")
    centre, profile = pilot_info(cells)
    catalogue = design_table(profile)
    chosen = choose(catalogue)

    # Archive stores six decimal places. All 781 far, near, and worst-case scores
    # are checked independently of the replay outcome columns.
    old = pd.read_csv(cm.RESULTS / "design-replays.csv.gz").query(
        "signal == 'mean' and n == 200 and tolerance == 'declared'").set_index("schedule")
    direct = catalogue.set_index("schedule").loc[old.index]
    err = np.abs(old[["psi_min_per_cell","psi_far_per_cell","psi_near_per_cell"]].to_numpy()
                 - direct[["absolute","far","near"]].to_numpy())
    assert len(old) == 781 and err.max() <= .50001e-6

    size = 200
    spec = designs.SIGNALS["mean"]
    held = cells.loc[cells.part != "pilot"]
    moments = {}
    for index, t in enumerate(cm.SCN_TIMES):
        at_t = held.loc[held.time == t]
        z = at_t.dyn_re.to_numpy() + 1j*at_t.dyn_im.to_numpy()
        rng = np.random.default_rng(cm.seed(2,0,index,designs.NS.index(size)))
        inds = rng.permuted(np.tile(np.arange(len(z)),(designs.REPLAYS,1)),axis=1)[:,:size]
        moments[t] = designs.statistic("mean", z[inds], centre)

    # Full-precision tolerances used in the original cell-level analysis. The displayed
    # per-schedule tolerance in the archived table is rounded to two decimal places.
    pilot = cells.loc[cells.part == "pilot"]
    zz = pilot.dyn_re.to_numpy()+1j*pilot.dyn_im.to_numpy()
    m = [cm.mean_stats(zz[pilot.time.to_numpy()==t],centre) for t in cm.SCN_TIMES]
    mu = np.array([a["M"] for a in m])
    rate = cm.argmax_rate(mu,profile.n_pilot.to_numpy()*abs(mu)/np.array([a["vperp"] for a in m]),
                          cm.SCN_TIMES,1)
    pilot_angle = np.rad2deg(np.angle(mu))
    replay = {}
    contrasts = []
    for k, group in chosen.groupby("K"):
        a = {t:cm.cone_arcs(v,c,size,cm.ALPHA/k,spec["period"]) for t,(v,c) in moments.items()}
        centers = {t:pair[0] for t,pair in a.items()}
        arcs = {t:pair[1] for t,pair in a.items()}
        for s in group.schedule.unique():
            tt = tuple(map(int,s.split("-")))
            ii = [cm.SCN_TIMES.index(t) for t in tt]
            tol = cm.required_tolerance(pilot_angle[ii],np.array(tt),rate,spec["period_deg"])
            joint = schedule_events(centers,arcs,tt,tol)
            assert abs(joint.mean()-old.loc[s,"observed excl all"]) < 1e-12
            replay[s] = joint
        abs_name = group.loc[group.rule=="Absolute weighted separation","schedule"].item()
        norm_name = group.loc[group.rule=="Normalized weighted window","schedule"].item()
        delta = replay[abs_name].astype(int) - replay[norm_name].astype(int)
        contrasts.append(dict(K=k,absolute_schedule=abs_name,window_schedule=norm_name,
                              paired_replays=len(delta),absolute_only=int((delta==1).sum()),
                              window_only=int((delta==-1).sum()),both=int((replay[abs_name]&replay[norm_name]).sum()),
                              neither=int((~replay[abs_name]&~replay[norm_name]).sum()),
                              difference_points=100*delta.mean(),
                              monte_carlo_se_points=100*delta.std(ddof=1)/np.sqrt(len(delta))))
    chosen["joint_success"] = [replay[s].mean() for s in chosen.schedule]
    profile.to_csv(cm.RESULTS / "planning-mean-information.csv",index=False)
    chosen.to_csv(cm.RESULTS / "weighted-window-comparison.csv",index=False)
    pd.DataFrame(contrasts).to_csv(cm.RESULTS / "weighted-window-paired-replays.csv",index=False)
    print("Pilot neurons:",int(profile.n_pilot.sum()),"| pilot rate:",rate)
    print("Max/min per-cell information:",profile.p_cell.max()/profile.p_cell.min())
    print("Maximum error vs 6-decimal archived scores, 781 schedules:",err.max())
    print(pd.DataFrame(contrasts).to_string(index=False))


if __name__ == "__main__":
    main()
