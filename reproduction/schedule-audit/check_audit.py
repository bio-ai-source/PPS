"""Verify every SCN rank and the paired Monte Carlo check using saved records."""
from pathlib import Path
import numpy as np
import pandas as pd

D=Path(__file__).resolve().parent
data=pd.read_csv(D/'scn-all-triples.csv')
summary=pd.read_csv(D/'scn-ranks.csv')
assert len(data)==880 and len(summary)==12
assert not data.duplicated(['budget','allowance','schedule']).any()
assert (data.both<=data.named).all() and (data.both<=data.localized).all()
assert (data.named<=data.retained).all() and (data.localized<=data.retained).all()
assert (data.draws==1000).all()
for r in summary.itertuples():
    g=data[(data.budget==r.budget)&(data.allowance==r.allowance)]
    assert len(g)==220 and g.regular.sum()==30
    value=g.loc[g.schedule==r.schedule,r.endpoint].item()
    assert (value,(g[r.endpoint]>value).sum(),(g[r.endpoint]==value).sum())==(r.successes,r.n_strictly_higher,r.n_tied_including_self)
    assert g.loc[g.regular==1,r.endpoint].max()==r.best_regular
    if r.endpoint=='both':
        assert (r.schedule,r.n_strictly_higher,r.n_tied_including_self)==('18-42-54',0,1)
d=data.query("budget==600 and allowance=='shared'").set_index('schedule')
table={'14-34-54':[992,675,0,0],'14-22-54':[993,754,0,0],
       '26-38-50':[632,452,421,408],'14-18-54':[998,888,0,0],
       '14-42-54':[998,532,869,510],'18-42-54':[1000,841,946,826]}
for key,row in table.items():
    np.testing.assert_array_equal(d.loc[key,['retained','named','localized','both']].to_numpy(int),row)
assert d[d.regular==1].both.max()==408 and (d.both>=800).sum()==1
raw=pd.read_csv(D/'scn-repeat-draws.csv')
assert len(raw)==10000 and raw.isin([0,1]).all().all()
np.testing.assert_array_equal(raw.sum().values,[8468,5476,4021])
for r in pd.read_csv(D/'scn-repeat.csv').itertuples():
    v=raw[r.design]
    diff=raw.iloc[:,0]-v
    assert (v.sum(),(diff==1).sum(),(diff==-1).sum())==(r.successes,r.combined_only,r.other_only)
    np.testing.assert_allclose([v.mean(),v.sem(),diff.mean(),diff.sem()],
        [r.success_rate,r.conditional_mcse,r.difference,r.paired_mcse],atol=1e-10)
print("Table 1, all 880 SCN records, 12 rank summaries and 10,000 paired draws verified.")
