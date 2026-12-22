"""Check combined-endpoint frequencies on new permutations of the same held-out cells."""
import sys
import numpy as np
import pandas as pd
from scn_all import BASE, HERE, w


def main():
    cells=pd.read_csv(w.cm.DERIVED/'scn-plane-neuron.csv.gz')
    t=cells.time.to_numpy()
    z=cells.dyn_re.to_numpy()+1j*cells.dyn_im.to_numpy()
    pilot=(cells.part=='pilot').to_numpy()
    held=(cells.part=='destructive').to_numpy()
    centre,wt,a,rate=w.pilots(z,t,pilot)
    plans,_=w.plan(wt)
    eta0=w.tolerance(a,rate,plans['PPS'][0])
    designs=pd.read_csv(BASE/'fixed-budget'/'scn-designs.csv')
    pick=designs[(designs.rule=='Combined forecast, equal counts') & (designs.budget==600)]
    assert len(pick)==1
    chosen=tuple(map(int,pick.circadian_times.iloc[0].split()))
    assert chosen==(18,42,54)
    band=plans['band'][0]
    archive=pd.read_csv(HERE/'scn-all-triples.csv')
    regular=archive.query("budget==600 and allowance=='shared' and regular==1")
    reg=tuple(map(int,regular.loc[regular.both.idxmax(),'schedule'].split('-')))
    triples={'Combined forecast':chosen,'Band PPS':band,'Best observed regular in first stream':reg}
    assert len(set(triples.values()))==3
    n=200
    streams={key:[] for key in triples}
    for block in range(10):
        arcs={}
        for i,ct in enumerate(w.TIMES):
            if not any(ct in x for x in triples.values()):continue
            pool=z[held & (t==ct)]
            rng=np.random.default_rng(np.random.SeedSequence([20261218,block,i]))
            idx=rng.permuted(np.tile(np.arange(len(pool)),(1000,1)),axis=1)[:,:n]
            mean,cov=w.designs.statistic('mean',pool[idx],centre)
            arcs[ct]=w.cm.cone_arcs(mean,cov,n,w.cm.ALPHA/3,2*np.pi)
        for key,tt in triples.items():
            _,flags,_=w.evaluate(arcs,tt,eta0)
            streams[key].append(flags['named'] & flags['localized_4'])
    primary=np.concatenate(streams['Combined forecast'])
    rows=[]
    for key,tt in triples.items():
        v=np.concatenate(streams[key])
        diff=primary.astype(float)-v
        rows.append(dict(design=key,CT='-'.join(map(str,tt)),replays=len(v),successes=int(v.sum()),
            success_rate=v.mean(),conditional_mcse=v.std(ddof=1)/np.sqrt(len(v)),
            combined_only=int((diff>0).sum()),other_only=int((diff<0).sum()),
            difference=diff.mean(),paired_mcse=diff.std(ddof=1)/np.sqrt(len(v))))
    df=pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(HERE/'scn-repeat.csv',index=False,float_format='%.10g')
    pd.DataFrame({k:np.concatenate(v).astype(int) for k,v in streams.items()}).to_csv(HERE/'scn-repeat-draws.csv',index=False)
if __name__=='__main__':main()
