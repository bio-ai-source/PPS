"""Design and evaluate complete SCN rate sets using the original held-out-cell draws."""
from itertools import combinations
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
sys.path.insert(0, str(PAPER/'seq-circadian'))
sys.path.insert(0, str(PAPER))
import common as cm
import designs
import pps

TIMES = np.asarray(cm.SCN_TIMES)
DOMAIN = tuple(cm.DOMAIN)
V0 = 15.1
TRUTH = np.linspace(15., 15.2, 5)
RIVALS = np.array([0.,12.,20.,30.])
BUDGETS = (25,50,100,200,400)
R = 1000
TRIPLES = np.array(list(combinations(range(len(TIMES)),3)))
GRID = np.linspace(*DOMAIN,901)
COLORS = {'PPS':'#195694','normalized':'#bc5e1a','regular':'#6a7079','band':'#007b68'}
LABELS = {'PPS':'Four rivals: PPS / local Fisher','normalized':'Four rivals: normalized weighted window',
          'regular':'Four rivals: regular by pilot PPS','band':'Broad range: PPS / normalized weighted window'}


def gap_grid(radius=2., centre=V0):
    """Separation is even. Both exterior portions of the rate domain give this gap range."""
    upper = max(centre-DOMAIN[0], DOMAIN[1]-centre)
    return np.linspace(radius, upper, int(np.ceil((upper-radius)/.01))+1)


def scores(weights, gaps):
    """Evaluate min_h (sum(w)-abs(sum(w exp(i h t))))/2 on each triple."""
    t = TIMES[TRIPLES]
    w = np.asarray(weights)[TRIPLES]
    total = w.sum(axis=1)
    phases = {int(dt):np.cos(np.deg2rad(gaps*dt)) for dt in np.unique(t[:,2,None]-t)}
    phases.update({int(dt):np.cos(np.deg2rad(gaps*dt)) for dt in np.unique(t[:,1]-t[:,0])})
    scores = []
    for idx in range(len(t)):
        square = sum(w[idx]**2)
        for j,k in ((1,0),(2,0),(2,1)):
            square = square+2*w[idx,j]*w[idx,k]*phases[t[idx,j]-t[idx,k]]
        scores.append((total[idx]-np.sqrt(max(0.,square.max())))/2.)
    return np.asarray(scores)


def winners(values, mask=None):
    valid=np.arange(len(values)) if mask is None else np.flatnonzero(mask)
    best=np.max(values[valid])
    return valid[np.isclose(values[valid],best,rtol=1e-10,atol=1e-12)]


def plan(weights, radius=2., centre=V0):
    total=weights[TRIPLES].sum(axis=1)
    t=TIMES[TRIPLES]
    qt=weights[TRIPLES]
    local=np.sum(qt*(t-np.sum(t*qt,axis=1)[:,None]/total[:,None])**2,axis=1)
    named=scores(weights, RIVALS-V0)
    broad=scores(weights,gap_grid(radius,centre))
    flat=scores(np.ones(len(TIMES)),gap_grid(radius,centre))
    regular=np.diff(t,axis=1)
    rules={'PPS':winners(named), 'normalized':winners(named/total),
           'regular':winners(named,regular[:,0]==regular[:,1]), 'fisher':winners(local),
           'band':winners(broad),'band_normalized':winners(broad/total),'band_flat':winners(flat)}
    times=lambda idx:tuple(int(x) for x in t[idx])
    table=pd.DataFrame(dict(schedule=['-'.join(map(str,v)) for v in t],total=total,
                  named=named,normalized=named/total,local=local,broad=broad,
                  broad_normalized=broad/total,broad_flat=flat))
    return {key:[times(i) for i in inds] for key,inds in rules.items()},table


def pilots(z,times,mask):
    groups=[z[mask & (times==t)] for t in TIMES]
    centre=np.mean([g.mean() for g in groups])
    stats=[cm.mean_stats(g,centre) for g in groups]
    means=np.array([s['M'] for s in stats])
    weights=np.array([s['p_cell'] for s in stats])
    prof_w=np.array([len(g)*abs(s['M'])/s['vperp'] for g,s in zip(groups,stats)])
    rate=cm.argmax_rate(means,prof_w,TIMES,1)
    return centre,weights,np.angle(means,deg=True),rate


def tolerance(angles,rate,times):
    indices=np.searchsorted(TIMES,times)
    return cm.required_tolerance(angles[indices],np.array(times),rate,360.)


def replay_arcs(pools,centre,n,used):
    result={}
    for t in sorted(used):
        i=list(TIMES).index(t)
        z=pools[t]
        rng=np.random.default_rng(cm.seed(2,0,i,BUDGETS.index(n)))
        idx=rng.permuted(np.tile(np.arange(len(z)),(R,1)),axis=1)[:,:n]
        val,cov=designs.statistic('mean',z[idx],centre)
        result[t]=cm.cone_arcs(val,cov,n,cm.ALPHA/3,2*np.pi)
    return result


def exact_sets(c,r,t):
    """Enumerate both 360-degree lifts. Pairwise linear inequalities suffice for a common phase on a line."""
    domain_lo,domain_hi=DOMAIN
    ls,us=c-r,c+r
    def lifts(j):
        gap=t[j]-t[0]
        bottom=np.ceil((ls[:,0]+domain_lo*gap-us[:,j])/360-1e-12).min()
        top=np.floor((us[:,0]+domain_hi*gap-ls[:,j])/360+1e-12).max()
        return range(int(bottom),int(top)+1)
    allpieces=[[] for _ in c]
    for j in lifts(1):
        l1,u1=ls[:,1]+360*j,us[:,1]+360*j
        lo01=np.maximum(domain_lo,(l1-us[:,0])/(t[1]-t[0]))
        hi01=np.minimum(domain_hi,(u1-ls[:,0])/(t[1]-t[0]))
        for k in lifts(2):
            l2,u2=ls[:,2]+360*k,us[:,2]+360*k
            lo=np.maximum.reduce([lo01,(l2-us[:,0])/(t[2]-t[0]),(l2-u1)/(t[2]-t[1])])
            hi=np.minimum.reduce([hi01,(u2-ls[:,0])/(t[2]-t[0]),(u2-l1)/(t[2]-t[1])])
            for i in np.flatnonzero(lo<=hi):
                allpieces[i].append((lo[i],hi[i]))
    for i,pieces in enumerate(allpieces):
        merged=[]
        for lo,hi in sorted(pieces):
            if merged and lo<=merged[-1][1]+1e-12:
                merged[-1][1]=max(merged[-1][1],hi)
            else:
                merged.append([lo,hi])
        allpieces[i]=merged
    return allpieces


def evaluate(arcs,times,eta,check=False,curve=False):
    centres=np.column_stack([arcs[t][0] for t in times])
    widths=np.minimum(180.,np.rad2deg(np.column_stack([arcs[t][1] for t in times]))+eta)
    cc=np.rad2deg(centres)
    sets=exact_sets(cc,widths,np.array(times))
    rates=np.r_[TRUTH,RIVALS,24.]
    acc=cm.accepts(centres,np.deg2rad(widths),np.array(times)-times[0],np.deg2rad(rates),2*np.pi)
    ref=acc[:,:5].any(axis=1); named=ref & ~acc[:,5:9].any(axis=1)
    span=np.array([s[-1][1]-s[0][0] if s else np.nan for s in sets])
    lengths=np.array([sum(b-a for a,b in s) for s in sets])
    components=np.array([len(s) for s in sets])
    loc=lambda rad:ref & np.array([bool(s) and s[0][0]>=V0-rad and s[-1][1]<=V0+rad for s in sets])
    events={'reference':ref,'named':named,'reference_single':ref&(components==1),
            'disconnected':components>1,'accepts_24':acc[:,-1],
            'localized_1':loc(1.),'localized_2':loc(2.),'localized_4':loc(4.)}
    data={key+'_n':int(v.sum()) for key,v in events.items()}
    data.update(empty_n=int((components==0).sum()),joint_named_accepts_24=int((named&acc[:,-1]).sum()),
              named_disconnected_n=int((named&(components>1)).sum()),median_branches=float(np.median(components)),
              median_total_width=float(np.median(lengths)),median_span_nonempty=float(np.nanmedian(span)))
    if check:
        for i,pieces in enumerate(sets):
            expected=pps._project([(t,[(cc[i,j]-widths[i,j],cc[i,j]+widths[i,j])])
                                  for j,t in enumerate(times)],DOMAIN,360.)
            np.testing.assert_allclose(pieces,expected,atol=1e-9,rtol=0.)
    if curve:
        probs=cm.accepts(centres,np.deg2rad(widths),np.array(times)-times[0],np.deg2rad(GRID),2*np.pi).mean(axis=0)
    else: probs=None
    return data,events,probs


def draw(curves,table):
    fig,(a,b)=plt.subplots(1,2,figsize=(8.6,3.4),gridspec_kw={'width_ratios':[1.5,1]})
    a.axvspan(V0-2,V0+2,color='#d9dedc',alpha=.55,lw=0)
    for i,(rule,color) in enumerate(COLORS.items()):
        d=curves[curves.rule==rule]
        a.plot(d.rate,100*d.acceptance,color=color,ls='--' if rule=='regular' else '-',lw=1.65,label=LABELS[rule])
        row=table[table.rule==rule].iloc[0]
        b.plot([row[c]/10 for c in ('named_n','localized_4_n','localized_2_n')],np.arange(3)+(i-1.5)*.12,
               ls='none',marker=['o','s','^','D'][i],color=color,ms=4.5)
    a.plot(RIVALS,np.zeros(4),'|',color='black',ms=7)
    a.set(xlim=DOMAIN,ylim=(-3,103),xlabel='Candidate rate (degrees per hour)',ylabel='Replays accepting the rate (%)')
    b.set(yticks=[0,1,2],yticklabels=['All four rivals\nexcluded','Whole set\nwithin ±4°/h','Whole set\nwithin ±2°/h'],
          xlabel='Replays meeting endpoint (%)',ylim=(2.6,-.55),xlim=(-3,104))
    b.grid(False)
    for label,axis in zip('ab',(a,b)):
        axis.text(-.12,1.045,label,transform=axis.transAxes,fontweight='bold',fontsize=11)
        axis.spines[['top','right']].set_visible(False);axis.tick_params(labelsize=8)
        axis.xaxis.label.set_size(9);axis.yaxis.label.set_size(9)
    fig.legend(*a.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,0),frameon=False,ncol=2,fontsize=7.5)
    fig.subplots_adjust(left=.08,right=.99,top=.94,bottom=.28,wspace=.76)
    fig.savefig(HERE/'whole-domain.pdf',bbox_inches='tight',metadata={'CreationDate':None,'ModDate':None});plt.close(fig)


def main():
    cells=pd.read_csv(cm.DERIVED/'scn-plane-neuron.csv.gz')
    t=cells.time.to_numpy(); z=cells.dyn_re.to_numpy()+1j*cells.dyn_im.to_numpy(); mask=(cells.part=='pilot').to_numpy()
    centre,w,angles,rate=pilots(z,t,mask)
    plans,table=plan(w)
    table.to_csv(HERE/'pilot_scores.csv',index=False,float_format='%.10g')
    assert plans['band']==plans['band_normalized'] and plans['PPS']==plans['fisher']
    sched={r:plans[r][0] for r in ('PPS','normalized','regular','band')}
    for i,ss in enumerate(plans['band_flat']):sched['flat_'+str(i+1)]=ss
    own={key:tolerance(angles,rate,ss) for key,ss in sched.items()}
    sensitivity=[]
    for tag,v,r in [('reference',V0,2.),('pilot',rate,2.),('guard_reference_band',15.2,2.),('narrow',V0,1.),('wide',V0,4.)]:
        choices,_=plan(w,r,v)
        for key in ('band','band_normalized','band_flat'):
            for times in choices[key]:sensitivity.append(dict(target=tag,centre=v,radius=r,rule=key,schedule='-'.join(map(str,times))))
    pd.DataFrame(sensitivity).to_csv(HERE/'band_sensitivity.csv',index=False)
    pools={i:z[(~mask)&(t==i)] for i in TIMES}
    source=pd.read_csv(cm.RESULTS/'design-replays.csv.gz').query("signal=='mean' and K==3").set_index(['n','schedule','tolerance'])
    rows=[];curves=[];pairs=[]
    for n in BUDGETS:
        arcs=replay_arcs(pools,centre,n,{i for ss in sched.values() for i in ss})
        for regime,et in {'own':None,'zero':0.,'common_pps':own['PPS'],'common_window':own['normalized']}.items():
            flags={}
            for rule,ss in sched.items():
                eta=own[rule] if et is None else et
                primary=n==200 and regime=='common_pps'
                d,flags[rule],cv=evaluate(arcs,ss,eta,check=primary,curve=primary and rule in COLORS)
                sstr='-'.join(map(str,ss))
                if regime in ('own','zero'):
                    original=source.loc[(n,sstr,'declared' if regime=='own' else 'none'),'observed excl all']
                    assert d['named_n']==int(round(R*original))
                rows.append(dict(rule=rule,schedule=sstr,n_each=n,n_total=3*n,regime=regime,eta_deg=eta,replays=R,**d))
                if cv is not None:curves.append(pd.DataFrame(dict(rule=rule,rate=GRID,acceptance=cv)))
            for rule in sched:
                if rule=='PPS': continue
                for key,e in flags['PPS'].items():
                    other=flags[rule][key]; delta=e.astype(float)-other.astype(float)
                    pairs.append(dict(n_each=n,regime=regime,reference_rule='PPS',other_rule=rule,endpoint=key,paired_R=R,
                                  difference_pp=100*delta.mean(),conditional_mcse_pp=100*delta.std(ddof=1)/np.sqrt(R),
                                  reference_only_n=(e&~other).sum(),other_only_n=(other&~e).sum()))
    df=pd.DataFrame(rows); cc=pd.concat(curves)
    for data,name in [(df,'whole_domain'),(cc,'acceptance_curves'),(pd.DataFrame(pairs),'paired_endpoints')]:
        data.to_csv(HERE/(name+'.csv'),index=False,float_format='%.10g')
    primary=df.query("n_each==200 and regime=='common_pps'")
    draw(cc,primary)
    print(primary.to_string(index=False))


if __name__=='__main__': main()
