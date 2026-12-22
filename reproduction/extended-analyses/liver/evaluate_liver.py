"""Whole-animal holdout of planning and evaluation in the entrained liver atlas."""
import itertools
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "seq-circadian"))
import common as cm
from designs import statistic

TIMES = np.array([0, 6, 12, 18])
SCHEDULES = list(itertools.combinations(range(4), 3))
RATES = np.array([15., 0., 12., 20., 30., 75.])
BUDGETS = (50, 100, 200)
R = 300
OUTCOMES = ["heldout_reference", "joint_exclude_four", "joint_exclude_distant", "retain_and_exclude_exact_alias",
            "exclude_12", "exclude_20", "retain_exclude_12", "retain_exclude_20"]


def design_rules(information):
    scores = {k: [] for k in ("PPS", "Normalized window", "Local Fisher", "Flat window")}
    for indices in SCHEDULES:
        t = TIMES[list(indices)]
        w = information[list(indices)]
        gaps = RATES[1:5] - RATES[0]
        p = cm.psi_profile(gaps,t,w,1).min()
        scores["PPS"].append(p)
        scores["Normalized window"].append(p / sum(w))
        scores["Local Fisher"].append(np.sum(w * (t - np.average(t,weights=w))**2))
        scores["Flat window"].append(cm.psi_profile(gaps,t,np.ones(len(t)),1).min())
    choices = {k: np.flatnonzero(np.isclose(v,np.max(v),rtol=1e-10,atol=1e-12)).tolist() for k,v in scores.items()}
    choices["Equal spacing"] = [0,3]
    return choices, scores


def run():
    cells = pd.read_csv(HERE / "liver-clock-cells.csv.gz")
    labels = cells.mouse.to_numpy()
    mice = [sorted(g.mouse.unique()) for _,g in cells.groupby("zt",sort=True)]
    assert len(cells) == 18378 and list(map(len,mice)) == [3,2,3,2]
    expr, depth = cm.log_expression(cells,cm.CLOCK_MOUSE)
    masks = {m: labels == m for tier in mice for m in tier}
    rng = np.random.default_rng(6145197)
    sample_idx = {}
    for m,mask in masks.items():
        for n in BUDGETS:
            sample_idx[m,n] = np.stack([rng.choice(mask.sum(),n,replace=False) for _ in range(R)])
    fold_settings, angles, tests, summaries, dense = [], [], [], [], []
    for fold,pilot in enumerate(itertools.product(*mice),1):
        train = np.isin(labels,pilot)
        plane = cm.Plane(expr[train],depth[train],cm.CLOCK_MOUSE,cm.CANONICAL_MOUSE)
        z = plane.project(expr,depth)
        raw = {m: z[mask] for m,mask in masks.items()}
        centre = np.mean([raw[m].mean() for m in pilot])
        means = {m: zz.mean()-centre for m,zz in raw.items()}
        pilot_info = np.array([cm.mean_stats(raw[m],centre)["p_cell"] for m in pilot])
        eta = cm.required_tolerance(np.degrees(np.angle([means[m] for m in pilot])),TIMES,15,360)
        remaining = [[m for m in group if m != p] for group,p in zip(mice,pilot)]
        choices,scores = design_rules(pilot_info)
        for j,idx in enumerate(SCHEDULES):
            fold_settings.append(dict(fold=fold,pilot_mice=" ".join(pilot),schedule="-".join(str(TIMES[i]) for i in idx),pilot_tolerance_deg=eta,
                                      **{k+"_score":v[j] for k,v in scores.items()},
                                      **{k+"_selected":j in v for k,v in choices.items()}))
        for m in masks:
            angles.append(dict(fold=fold,mouse=m,role="training" if m in pilot else "held_out",
                               zt=int(m[2:4]),cells=len(raw[m]),mean_real=means[m].real,mean_imag=means[m].imag,
                               mean_direction_deg=np.degrees(np.angle(means[m])),direction_information=cm.mean_stats(raw[m],centre)["p_cell"]))
        for role,group in [("training",pilot)]+[("held_out",combo) for combo in itertools.product(*remaining)]:
            A=np.array([means[m] for m in group])
            zeta=cm.required_tolerance(np.degrees(np.angle(A)),TIMES,15,360)
            rr=cm.argmax_rate(A/abs(A),np.ones(4),TIMES,1)
            dense.append(dict(fold=fold,role=role,mice=" ".join(group),rate_deg_h=rr,reference_tolerance_deg=zeta))
        for n in BUDGETS:
            arcs = {}
            for group in remaining:
                for m in group:
                    value, cov = statistic("mean",raw[m][sample_idx[m,n]],centre)
                    arcs[m] = cm.cone_arcs(value,cov,n,.05/3,2*np.pi)
            for condition,tol in [("pilot_four_time",eta),("common_10deg",10.),("zero",0.)]:
                fold_results = []
                for idx in SCHEDULES:
                    t = TIMES[list(idx)]
                    schedule = "-".join(map(str,t))
                    animal_values = []
                    for group in itertools.product(*[remaining[i] for i in idx]):
                        assert set(group).isdisjoint(pilot)
                        centres,widths = zip(*[arcs[m] for m in group])
                        ok = cm.accepts(np.stack(centres,axis=1),
                                        np.minimum(np.pi,np.stack(widths,axis=1)+np.deg2rad(tol)),
                                        t,np.deg2rad(RATES),2*np.pi)
                        assert np.array_equal(ok[:,0],ok[:,5])
                        ref=ok[:,0]
                        values = np.array([ref.mean(),(ref & ~ok[:,1:5].any(1)).mean(),
                                       (ref & ~ok[:,1] & ~ok[:,4]).mean(), (ref & ~ok[:,5]).mean(),
                                       (~ok[:,2]).mean(), (~ok[:,3]).mean(),
                                       (ref & ~ok[:,2]).mean(), (ref & ~ok[:,3]).mean()])
                        animal_values.append(values)
                        tests.append(dict(fold=fold,training_mice=" ".join(pilot),test_mice=" ".join(group),
                            schedule=schedule,n_cells=n,tolerance=condition,tolerance_deg=tol,replays=R,
                            **dict(zip(OUTCOMES,values))))
                    fold_results.append(np.mean(animal_values,axis=0))
                for rule,sele in choices.items():
                    value=np.mean([fold_results[j] for j in sele],axis=0)
                    summaries.append(dict(fold=fold,rule=rule,n_cells=n,tolerance=condition,
                                          **dict(zip(OUTCOMES,value))))
    source = {"liver-clock-moments":angles,"liver-rates":dense,"liver-schedules":fold_settings,
              "liver-animal-tests":tests,"liver-folds":summaries}
    for name,rows in source.items():
        pd.DataFrame(rows).to_csv(HERE/(name+".csv.gz"),index=False,float_format="%.10g",compression={"method":"gzip","mtime":0})
    summary=pd.DataFrame(summaries).groupby(["rule","n_cells","tolerance"],as_index=False)[OUTCOMES].mean()
    summary.to_csv(HERE / "liver-summary.csv",index=False,float_format="%.10g")
    assert len(tests) == 3888 and summary.retain_and_exclude_exact_alias.eq(0).all()
    print(summary.query("tolerance == 'pilot_four_time'").to_string(index=False))


if __name__ == "__main__":
    run()
