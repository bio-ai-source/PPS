"""Verify the article displays and cross-cohort matching from the bundled tables."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from fig06 import clock_vectors
from fig08 import values_scn
from fig10 import inputs
from period import analysis

here=Path(__file__).resolve().parent
root=here.parent

def main():
    ref=here/'data'
    p,mu=clock_vectors()
    assert p.n_pilot.sum()==3038 and np.isclose(abs(mu[p.time==58][0]),.025,atol=.0005)
    x=values_scn()
    pd.testing.assert_frame_equal(x,pd.read_csv(ref/'Figure-08a-expression.csv',index_col='time'),rtol=1e-8,atol=1e-8)
    assert (x.loc[[14,18],'Arntl']>0).all() and (x.loc[54,['Dbp','Per1','Per2']]>0).all()
    cent,genes=inputs()
    pd.testing.assert_frame_equal(genes,pd.read_csv(ref/'Figure-10ab-expression.csv'),rtol=1e-9,atol=1e-11)
    assert list(genes[genes.labelled_maximum==1].zt)==[6,14,22,7,15,23]
    raw=pd.read_csv(here/'period/input/liver_centroids.csv')
    pd.testing.assert_frame_equal(raw,cent[raw.columns],rtol=0,atol=1e-7)
    tables=pd.read_csv(root/'schedule-audit/scn-all-triples.csv').query("budget==600 and allowance=='shared'")
    counts=pd.read_csv(here/'period/input/scn_counts.csv')
    assert len(tables)==220 and tables.regular.sum()==30
    for r in counts.itertuples():
        a=tables[tables.schedule==r.ct].iloc[0]
        assert (a.draws,a.localized,a.both)==(r.replays,r.localized,r.both)
        if r.rule=='Best regular':
            assert a.regular==1 and a.both==tables[tables.regular==1].both.max()
    curves=pd.read_csv(root/'extended-analyses/scn/acceptance_curves.csv').query('rate==24').set_index('rule')
    np.testing.assert_allclose(curves.loc[['PPS','band'],'acceptance'],[.984,.007])
    for n in [50,100]:
        c=pd.read_csv(root/'extended-analyses/liver/liver-folds.csv.gz')
        v=c[(c.tolerance=='pilot_four_time')&(c.n_cells==n)].pivot(index='fold',columns='rule',values='joint_exclude_distant')
        assert len(v)==36 and (v.PPS>v['Equal spacing']).all()
    assert (v.PPS>v['Normalized window']).sum()==20 and (v.PPS==v['Normalized window']).sum()==16
    probe=here/'period/results'
    import tempfile
    with tempfile.TemporaryDirectory() as temp:
        analysis.OUT=Path(temp)
        analysis.scn()
        analysis.liver()
        matched=pd.DataFrame(analysis.align_harvests())
        assert matched.groupby('gaps_h').joint_in_both_studies.sum().to_dict()=={'4-8-12':8,'4-4-16':0,'8-8-8':0}
        for src in probe.glob('*.csv'):
            pd.testing.assert_frame_equal(pd.read_csv(src),pd.read_csv(analysis.OUT/src.name),rtol=1e-9,atol=1e-10)
    print('Verified pilot centres, SCN and liver expression, 15-hour contrast, paired animal splits and 20 calendar matches.')

if __name__=='__main__':
    main()
