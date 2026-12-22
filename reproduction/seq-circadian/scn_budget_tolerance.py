"""Compare PPS and the normalized weighted window over archived budgets and matched tolerances.

From reproduction/: python -I seq-circadian/scn_budget_tolerance.py
Uses existing pilot/held-out neuron coordinates, pilot-defined schedules, and original replay seeds.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def run(paper, output):
    sys.path.insert(0, str(paper.resolve() / 'seq-circadian'))
    import common as cm
    import compare_weighted_designs as matched
    import designs

    cells = pd.read_csv(cm.DERIVED / 'scn-plane-neuron.csv.gz')
    centre, information = matched.pilot_info(cells)
    catalogue = matched.choose(matched.design_table(information))
    rules = ['Absolute weighted separation', 'Normalized weighted window']
    locked = [catalogue.loc[(catalogue.K == 3) & (catalogue.rule == rule), 'schedule'].item()
              for rule in rules]
    schedules = [tuple(map(int, s.split('-'))) for s in locked]
    pilot = cells.loc[cells.part == 'pilot']
    held = cells.loc[cells.part != 'pilot']
    zp = pilot.dyn_re.to_numpy()+1j*pilot.dyn_im.to_numpy()
    mp = [cm.mean_stats(zp[pilot.time.to_numpy() == t], centre) for t in cm.SCN_TIMES]
    mu = np.array([g['M'] for g in mp])
    pilot_rate = cm.argmax_rate(mu, information.n_pilot.to_numpy()*abs(mu)/[g['vperp'] for g in mp],
                                cm.SCN_TIMES, 1)
    spec = designs.SIGNALS['mean']
    own = []
    for times in schedules:
        indices = [cm.SCN_TIMES.index(t) for t in times]
        own.append(cm.required_tolerance(np.rad2deg(np.angle(mu[indices])), np.array(times),
                                         pilot_rate, spec['period_deg']))
    regimes = {'schedule_specific': own, 'common_zero': [0, 0],
               'common_pps_pilot': [own[0]]*2, 'common_window_pilot': [own[1]]*2}
    archive = pd.read_csv(cm.RESULTS/'design-replays.csv.gz').query(
        "signal == 'mean' and K == 3").set_index(['n','schedule','tolerance'])
    records = []
    for ni, size in enumerate(designs.NS):
        centres = {}
        widths = {}
        for t in set(schedules[0]) | set(schedules[1]):
            subset = held.loc[held.time==t]
            z = subset.dyn_re.to_numpy() + 1j*subset.dyn_im.to_numpy()
            rng = np.random.default_rng(cm.seed(2,0,cm.SCN_TIMES.index(t),ni))
            indices = rng.permuted(np.tile(np.arange(len(z)), (designs.REPLAYS,1)), axis=1)[:, :size]
            moment, cov = designs.statistic('mean',z[indices],centre)
            centres[t],widths[t] = cm.cone_arcs(moment,cov,size,cm.ALPHA/3,spec['period'])
        for regime, tol in regimes.items():
            events = [matched.schedule_events(centres,widths,sched,eta)
                      for sched,eta in zip(schedules,tol)]
            if regime in ('schedule_specific','common_zero'):
                key = 'declared' if regime=='schedule_specific' else 'none'
                for sched,event in zip(locked,events):
                    assert abs(archive.loc[(size,sched,key),'observed excl all']-np.mean(event)) < 1e-12
            u, v = events
            delta = u.astype(float)-v.astype(float)
            records.append(dict(n_each=size, total_neurons=3*size, tolerance_regime=regime,
                pps_schedule=locked[0], normalized_schedule=locked[1],
                pps_tolerance_deg=tol[0], normalized_tolerance_deg=tol[1],
                paired_replays=len(delta), pps_joint=u.mean(), normalized_joint=v.mean(),
                pps_only=np.sum(u & ~v), normalized_only=np.sum(v & ~u),
                both_success=np.sum(u & v), neither_success=np.sum(~u & ~v),
                difference_pp=100*delta.mean(), conditional_mcse_pp=100*delta.std(ddof=1)/np.sqrt(len(delta))))
    data = pd.DataFrame(records)
    data.to_csv(output, index=False, float_format='%.10g')
    print(data[['n_each','tolerance_regime','pps_joint','normalized_joint','difference_pp',
                'conditional_mcse_pp']].to_string(index=False))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument('--paper',type=Path,default=here.parent)
    parser.add_argument('--output',type=Path,default=here/'results'/'scn_budget_tolerance.csv')
    args=parser.parse_args()
    run(args.paper,args.output)
