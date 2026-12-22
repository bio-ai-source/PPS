"""Evaluate all SCN triples. No selection on replay outcomes.

Uses exactly the archived pilot coordinates, cell pools, permutations and
rate-set evaluation. The common allowance is the one used in Fig. 9. The
second analysis assigns each triple its own pilot-derived allowance.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'extended-analyses'
sys.path.insert(0, str(BASE/'scn'))
import whole_domain as w

def main():
    cells = pd.read_csv(w.cm.DERIVED/'scn-plane-neuron.csv.gz')
    t = cells.time.to_numpy()
    z = cells.dyn_re.to_numpy()+1j*cells.dyn_im.to_numpy()
    pilot = (cells.part=='pilot').to_numpy()
    held = (cells.part=='destructive').to_numpy()
    assert (pilot.sum(),held.sum())==(3038,11602) and (pilot^held).all()
    centre,wt,a,rate = w.pilots(z,t,pilot)
    plans,scores=w.plan(wt)
    eta0 = w.tolerance(a,rate,plans['PPS'][0])
    pools={s:z[held & (t==s)] for s in w.TIMES}
    print('Smallest pool',min(map(len,pools.values())),flush=True)
    base=pd.read_csv(BASE/'fixed-budget'/'scn-designs.csv')
    combined=base[base.rule=='Combined forecast, equal counts'].set_index('budget')
    records=[]
    for n in (100,200):
        assert min(map(len,pools.values()))>=n
        arcs=w.replay_arcs(pools,centre,n,w.TIMES)
        cf=tuple(map(int,combined.loc[3*n,'circadian_times'].split()))
        for row,idx in zip(scores.itertuples(),w.TRIPLES):
            times=tuple(w.TIMES[idx])
            assert row.schedule=='-'.join(map(str,times))
            for regime,eta in [('shared',eta0),('own',w.tolerance(a,rate,times))]:
                r,events,_=w.evaluate(arcs,times,eta)
                both=int(np.sum(events['named'] & events['localized_4']))
                records.append(dict(budget=3*n,schedule=row.schedule,regular=int(np.ptp(np.diff(times))==0),
                    allowance=regime,eta=eta,draws=w.R,selected_named=int(times in plans['PPS']),
                    selected_band=int(times in plans['band']),selected_combined=int(times==cf),
                    retained=r['reference_n'],named=r['named_n'],localized=r['localized_4_n'],both=both,
                    components=r['median_branches'],width=r['median_total_width']))
        print('Evaluated',n,flush=True)
    d=pd.DataFrame(records)
    # Reconcile every comparable row with the original files, including
    # the two tied unweighted designs. These assertions are independent of ranking.
    arch=pd.read_csv(w.HERE/'whole_domain.csv')
    ncheck=0
    for x in arch.itertuples():
        if x.regime not in ['own','common_pps'] or x.n_each not in (100,200):continue
        key='own' if x.regime=='own' else 'shared'
        y=d[(d.schedule==x.schedule)&(d.budget==x.n_total)&(d.allowance==key)].iloc[0]
        assert (y.retained,y.named,y.localized)==(x.reference_n,x.named_n,x.localized_4_n)
        ncheck+=1
    for x in base.itertuples():
        if len(set(x.cell_counts.split()))!=1: continue
        y=d[(d.schedule==x.circadian_times.replace(' ','-'))&(d.budget==x.budget)&(d.allowance=='shared')].iloc[0]
        np.testing.assert_allclose(np.array([y.retained,y.named,y.localized,y.both])/w.R,[x.reference,x.named,x.localized_4,x.named_and_localized_4],atol=1e-12)
        ncheck+=1
    print('Checked records:',ncheck)
    summary=[]
    for (budget,regime),u in d.groupby(['budget','allowance']):
        assert len(u)==220 and u.regular.sum()==30
        for endpoint,selector in [('named','named'),('localized','band'),('both','combined')]:
            v=u.loc[u['selected_'+selector]==1]
            assert len(v)==1
            val=int(v[endpoint].iloc[0])
            summary.append(dict(budget=budget,allowance=regime,endpoint=endpoint,schedule=v.schedule.iloc[0],successes=val,
                draws=w.R,n_strictly_higher=int((u[endpoint]>val).sum()),n_tied_including_self=int((u[endpoint]==val).sum()),
                n_nonzero=int((u[endpoint]>0).sum()),n_ge_80pct=int((u[endpoint]>=.8*w.R).sum()),median=np.median(u[endpoint]),maximum=u[endpoint].max(),
                best_regular=u.loc[u.regular==1,endpoint].max(),regular_count=u.regular.sum(),total_count=len(u)))
    s=pd.DataFrame(summary)
    print(s.to_string(index=False))
    d.to_csv(HERE/'scn-all-triples.csv',index=False,float_format='%.10g')
    s.to_csv(HERE/'scn-ranks.csv',index=False)
if __name__=='__main__': main()
