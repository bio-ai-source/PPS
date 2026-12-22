"""Four-visit whole-set experiment on 150 distinct tracks per replay."""
from functools import lru_cache
from itertools import combinations

import numpy as np
import pandas as pd
from numba import njit

from rpe_budget import (HERE, FRACTIONS, Pilot, TRIALS, best, cm, geometry_scores, pilot_arc_draws,
                        serialize, train_indices)

FRAMES = np.asarray([(0, a, b, 72) for a,b in combinations(range(6,72,6),2)])
COUNTS = np.array([38,37,37,38])


@njit(cache=True)
def continuous_sets(centres, widths, times, gold):
    """Lift each of three arcs relative to the first; intersect all six pair constraints."""
    result = np.zeros((len(centres), 3), dtype=np.bool_)
    for r in range(len(centres)):
        c = centres[r]-centres[r,0]
        w = widths[r]
        # Time starts at zero; one axial turn corresponds to 180 degrees.
        lo, hi = -0.5, 0.5
        hull_lo, hull_hi = np.inf, -np.inf
        keep, upper, lower = False, False, False
        for j in range(int(np.ceil(times[1]*lo-c[1]-w[0]-w[1])), int(np.floor(times[1]*hi-c[1]+w[0]+w[1]))+1):
            b = c[1]+j
            l1, h1 = max(lo,(b-w[0]-w[1])/times[1]), min(hi,(b+w[0]+w[1])/times[1])
            for k in range(int(np.ceil(times[2]*l1-c[2]-w[0]-w[2])), int(np.floor(times[2]*h1-c[2]+w[0]+w[2]))+1):
                d = c[2]+k
                l2 = max(l1,(d-w[0]-w[2])/times[2],(d-b-w[1]-w[2])/(times[2]-times[1]))
                h2 = min(h1,(d+w[0]+w[2])/times[2],(d-b+w[1]+w[2])/(times[2]-times[1]))
                if l2 > h2: continue
                for m in range(int(np.ceil(times[3]*l2-c[3]-w[0]-w[3])), int(np.floor(times[3]*h2-c[3]+w[0]+w[3]))+1):
                    e = c[3]+m
                    left = max(l2,(e-w[0]-w[3])/times[3],(e-b-w[1]-w[3])/(times[3]-times[1]),
                               (e-d-w[2]-w[3])/(times[3]-times[2]))
                    right = min(h2,(e+w[0]+w[3])/times[3],(e-b+w[1]+w[3])/(times[3]-times[1]),
                                (e-d+w[2]+w[3])/(times[3]-times[2]))
                    if left <= right:
                        hull_lo, hull_hi = min(hull_lo,left), max(hull_hi,right)
                        keep |= left <= gold/180 <= right
                        upper |= left <= (gold+60)/180 <= right
                        lower |= left <= (gold-60)/180 <= right
        result[r,0] = keep
        result[r,1] = keep and not upper and not lower
        result[r,2] = keep and hull_lo >= (gold-10)/180 and hull_hi <= (gold+10)/180
    return result


def main():
    import pps
    pilots, banks, residuals = [], [], []
    for j,name in enumerate(cm.ACQUISITIONS):
        track=cm.population(name)
        p=Pilot(cm.complex_matrix(track, sorted(track),79),6)
        pilots.append(p)
        banks.append(pilot_arc_draws(p.moment,p.cell_cov,np.unique(COUNTS),256,[100312,j],visits_per_design=4))
        residuals.append(p.angle-p.intercept-p.slope*cm.TIMES)
    records = []
    for fold,group in enumerate(cm.ACQUISITIONS):
        train = train_indices(fold,"acquisition")
        info = 4 * np.mean([banks[j].information for j in train], axis=0)
        upper = max(max(abs(b-pilots[j].slope) for b in cm.DOMAIN) for j in train)
        gaps = np.linspace(10.,upper,int(np.ceil((upper-10.)/.05))+1)
        counts = np.tile(COUNTS,(len(FRAMES),1))
        pps_score, window, fisher = geometry_scores(cm.TIMES,FRAMES,counts,info,gaps,180.)
        flat = geometry_scores(cm.TIMES,FRAMES,np.ones_like(counts),np.ones(73),gaps,180.)[0]
        tracks=cm.population(group)
        _,gold_ids,test_ids=cm.split(sorted(tracks),FRACTIONS)
        gold=cm.dense_line(cm.complex_matrix(tracks,gold_ids,79),6)["slope"]
        z=cm.complex_matrix(tracks,test_ids,79)
        idx=cm.destructive_draws(np.random.default_rng(cm.seed(3,fold,6,50,1)),len(z),TRIALS,50).reshape(TRIALS,150)
        edges=np.r_[0,np.cumsum(COUNTS)]
        @lru_cache(maxsize=None)
        def arc(f,slot):
            return cm.wald_arcs(z[idx[:,edges[slot]:edges[slot+1]],6+f],alpha=.05/4)

        for shape in (False,True):
            correction=np.mean([residuals[j] for j in train],axis=0) if shape else np.zeros(73)
            forecast,tolerances=[],[]
            for fs in FRAMES:
                t=cm.TIMES[fs]
                eta=max(cm.required_tolerance(pilots[j].angle-correction,fs,pilots[j].slope) for j in train)
                tolerances.append(eta)
                numerator=0
                for j in train:
                    bank=banks[j]
                    pos=np.searchsorted(bank.counts,COUNTS)
                    c=bank.centres[pos,fs].T-correction[fs]/180
                    w=np.minimum(.5,bank.radii[pos,fs].T+eta/180)
                    numerator+=continuous_sets(c,w,t,pilots[j].slope)[:,2].sum()
                forecast.append(numerator/(len(train)*256))
            forecast=np.asarray(forecast)
            plans={"Whole-set forecast":[best(forecast,tie=pps_score)], "Band PPS":[best(pps_score)],
                   "Normalized band window":[best(window)],"Local Fisher":[best(fisher)],
                   "Unweighted band window":np.flatnonzero(np.isclose(flat,flat.max(),rtol=1e-12,atol=1e-13)),
                   "Equal spacing":np.flatnonzero((FRAMES==[0,24,48,72]).all(1)),
                   "Both quarter turns":np.flatnonzero((FRAMES==[0,18,54,72]).all(1))}
            for rule,choices in plans.items():
                for option in choices:
                    fs=FRAMES[option]
                    c,w=map(np.column_stack,zip(*(arc(f,s) for s,f in enumerate(fs))))
                    c=c/np.pi-correction[fs]/180.
                    w=np.minimum(.5,w/np.pi+tolerances[option]/180.)
                    observed=continuous_sets(c,w,cm.TIMES[fs],gold)
                    # Independent general K projector from pps.py, including full-circle arcs.
                    for k in range(12):
                        pieces=pps._project([(time,[((a-rad)*180,(a+rad)*180)]) for time,a,rad in zip(cm.TIMES[fs],c[k],w[k])],
                                            cm.DOMAIN,180.)
                        keep=any(low<=gold<=high for low,high in pieces)
                        assert bool(observed[k,0])==keep
                        assert bool(observed[k,2])==(keep and pieces[0][0]>=gold-10 and pieces[-1][1]<=gold+10)
                    records.append(dict(acquisition=group,training=" ".join(cm.ACQUISITIONS[j] for j in train),
                                    shape=int(shape),rule=rule,frames=serialize(fs),tied_choices=len(choices),budget=150,
                                    cell_counts=serialize(COUNTS),tolerance_deg=tolerances[option],forecast=forecast[option],
                                    replays=TRIALS,**dict(zip(("retention","joint","localized10"),observed.mean(0)))))
    pd.DataFrame(records).to_csv(HERE/"rpe-four-visits.csv",index=False,float_format="%.10g")
    print("Four-visit continuous sets checked against the independent general projector.")


if __name__=="__main__":
    main()
