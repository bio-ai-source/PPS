"""Reconstruct untreated RPE1 full-rate sets and charge the 60-cell snapshot pilot to the target budget.

Run from any working directory. Uses only the bundled FUCCI arrays and frozen planning
choices of the RPE1 analysis. All procedures share the same 6-hour target and held-out cells.
"""
from collections import Counter
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PAPER=HERE.parents[1]
sys.path.insert(0,str(PAPER/'pilot-light'))
import ladder
from prospective_prediction import FRACTIONS,MIDDLE,TRIALS
cm=ladder.cm
from rate_intervals import interval_summary


def intervals(centre,rad,frames,truth):
    """Exact periodic three-arc projection. Summarize the union and its extreme rates."""
    t=np.array(frames)/12.;period=np.pi;bound=np.pi/2
    c=(centre+period/2)%period-period/2
    limits=[int(np.floor(2+v*bound/period)) for v in t[1:]]
    lift=np.asarray([(0,a,b) for a,b in product(range(-limits[0],limits[0]+1),range(-limits[1],limits[1]+1))])
    out=[]
    for start in range(0,len(c),256):
        sl=slice(start,start+256); x=c[sl,None,:]+period*lift[None,:,:]
        lo=np.full(x.shape[:2],-bound);hi=np.full_like(lo,bound)
        for i,j in [(0,1),(0,2),(1,2)]:
            delta=x[:,:,j]-x[:,:,i];r=(rad[sl,j]+rad[sl,i])[:,None];dt=t[j]-t[i]
            lo=np.maximum(lo,(delta-r)/dt);hi=np.minimum(hi,(delta+r)/dt)
        inv=lo>hi+1e-13;lo[inv]=np.inf;hi[inv]=-np.inf
        ix=np.argsort(lo,axis=1);lo=np.take_along_axis(lo,ix,axis=1);hi=np.take_along_axis(hi,ix,axis=1)
        prev=np.column_stack([np.full(len(lo),-np.inf),np.maximum.accumulate(hi,axis=1)[:,:-1]])
        valid=np.isfinite(lo);ncomp=(valid & (lo>prev+1e-12)).sum(1)
        width=np.zeros_like(lo);np.subtract(hi,np.maximum(prev,lo),where=valid,out=width)
        total=np.degrees(np.maximum(width,0).sum(1));low=np.degrees(lo[:,0]);high=np.degrees(hi.max(1))
        hull=np.where(ncomp,high-low,0.)
        def covered(rate):
            v=np.radians(rate);return ((lo<=v+1e-13)&(hi>=v-1e-13)).any(1)
        keep=covered(truth);alias=keep&~covered(truth-60)&~covered(truth+60)
        within=lambda d: keep&(low>=truth-d)&(high<=truth+d)
        out.append(np.column_stack((keep,alias,ncomp>1,ncomp==1,total,hull,within(10),within(20),within(30),ncomp==0)))
    return np.concatenate(out)


METRICS=['retention','joint_dual_alias','disconnected','connected_nonempty','mean_total_width','mean_hull_width','joint_within_10','joint_within_20','joint_within_30','empty']


def snapshot_choices(z,origin,ai,tolerances):
    """Reproduce the original 200 sparse pilots; cache candidate/phase geometry across draws."""
    rng=np.random.default_rng(cm.seed(42,ai,origin));s=ladder.SNAPSHOT_FRAMES
    qhat=[]
    for _ in range(ladder.SNAPSHOT_DRAWS):
        idx=rng.permutation(len(z))[:60]
        q=[ladder.per_cell_information(z[idx[15*j:15*(j+1)],origin+k]) for j,k in enumerate(s)]
        qhat.append(np.exp(np.interp(np.arange(73)/12,np.array(s)/12,np.log(q))))
    kernels={}
    for m in MIDDLE:
        t=np.array([0,m,72])/12
        phase=ladder.PHASES[:,None]+np.deg2rad(cm.RIVAL)*t[None,:]
        margin=np.maximum(np.abs((phase+np.pi/2)%np.pi-np.pi/2)-2*np.deg2rad(tolerances[m]),0)
        kernels[m]=np.sin(margin)**2
    res=[]
    for weights in qhat:
        scores=[]
        for m in MIDDLE:
            frames=(0,m,72);q=weights[list(frames)]
            scores.append((float(np.min(kernels[m]@q)),cm.psi(cm.RIVAL,frames,np.sqrt(q/(4+q)),1),m))
        res.append(max(scores)[2])
    return Counter(res)


def source_table(name):
    return pd.read_csv(PAPER/'pilot-light'/'results'/name,dtype={'acquisition':str})


def paired_summary(d):
    rows=[]
    for start,group in d[d.total_target_cells==150].groupby('start_min'):
        for variable in ('joint_dual_alias','joint_within_10','disconnected','mean_total_width'):
            tab=group.pivot(index='acquisition',columns='rule',values=variable)
            for test,reference in [('snapshot pilot','quarter-late'),('snapshot pilot','prior only'),
                                    ('snapshot pilot','historical'),('historical','quarter-late'),
                                    ('history tolerance-aware','quarter-late')]:
                difference=tab[test]-tab[reference]
                rows.append(dict(start_min=start,metric=variable,rule=test,comparator=reference,
                         batches=len(difference),min_paired_difference=difference.min(),
                         median_paired_difference=difference.median(),max_paired_difference=difference.max(),
                         batches_higher=(difference>1e-10).sum(),batches_tied=(difference.abs()<=1e-10).sum(),
                         batches_lower=(difference< -1e-10).sum()))
    pd.DataFrame(rows).to_csv(HERE/'rpe-paired.csv',index=False,float_format='%.10g')


def plot_confirmed_results(records, summary):
    """Paired acquisitions, with the plotted medians checked against the summary table."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,
                         'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(7.8,3.45),sharey=True,
                          gridspec_kw={'width_ratios':[.86,1.35]})
    fig.subplots_adjust(left=.075,right=.985,bottom=.26,top=.83,wspace=.21)
    ink='#153245'; blue='#176483'; clay='#aa5034'; grey='#bdc7cb'
    a,b=axes
    for ax in axes:
        ax.spines[['right','top']].set_visible(False)
        ax.spines[['left','bottom']].set_color('#a8b6bd')
        ax.set_ylim(-8,108); ax.set_yticks([0,25,50,75,100]);ax.tick_params(axis='both',length=0,pad=4)
        ax.grid(False);ax.set_axisbelow(True)
    a.set_ylabel('Joint success (%)')
    a.set_title('a   Two resolution endpoints',loc='left',fontsize=10,fontweight='bold',color=ink,pad=14)
    b.set_title('b   Fixed budget of 150 target cells',loc='left',fontsize=10,fontweight='bold',color=ink,pad=14)

    def samples(origin,rule,metric):
        take=(records.start_min==origin)&(records.rule==rule)&(records.total_target_cells==150)
        values=100*records.loc[take].set_index('acquisition')[metric].sort_index()
        expected=summary[(summary.start_min==origin)&(summary.rule==rule)&(summary.total_target_cells==150)]
        assert len(values)==9 and len(expected)==1
        assert np.isclose(values.median(),100*expected.iloc[0][metric],atol=.000001)
        return values

    def pair(ax,x,first,second,colors,med_offsets):
        assert list(first.index)==list(second.index)
        arr=np.stack([first.to_numpy(),second.to_numpy()]);ax.plot(x,arr,color=grey,lw=.8,zorder=1)
        for j,color in enumerate(colors):
            ax.scatter([x[j]]*arr.shape[1],arr[j],s=13,facecolors='white',edgecolors=color,lw=.65,zorder=2)
            y=np.median(arr[j]);ax.scatter(x[j],y,marker='D',s=31,color=color,zorder=3)
            ax.annotate(f'{y:.2f}'.rstrip('0').rstrip('.')+'%',xy=(x[j],y),xytext=med_offsets[j],
                        textcoords='offset points',ha='center',va='center',fontsize=8.4,fontweight='bold',color=color,
                        bbox={'facecolor':'white','edgecolor':'none','pad':.7,'alpha':.9})
    pair(a,[0,1],samples(30,'historical','joint_dual_alias'),samples(30,'historical','joint_within_10'),
         [blue,clay],[(-5,11),(-5,11)])
    a.set_xlim(-.29,1.29);a.set_xticks([0,1],['Exclude both\n±60°/h rivals','Full set inside\n±10°/h']);
    for x,origin in [([0,.7],0),([1.9,2.6],30)]:
        pair(b,x,samples(origin,'snapshot pilot','joint_dual_alias'),samples(origin,'quarter-late','joint_dual_alias'),
             [clay,blue],[(-2,10),(3,10)])
    b.set_xlim(-.30,2.90);b.set_xticks([0,.7,1.9,2.6],['Pilot','Fixed','Pilot','Fixed']);
    for x,txt in [(.35,'At mitosis'),(2.25,'30 min after mitosis')]:
        b.text(x,-.11,txt,transform=b.get_xaxis_transform(),ha='center',va='top',fontsize=8,color=ink)
    handles=[Line2D([0],[0],marker='o',color=grey,markeredgecolor=ink,markerfacecolor='white',markersize=4,lw=.8,label='Acquisition'),
             Line2D([0],[0],marker='D',color=ink,markersize=4,lw=0,label='Median across nine acquisitions')]
    fig.legend(handles=handles,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.005),fontsize=8)
    fig.savefig(HERE/'rpe-full-set-budget.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


def run():
    baseline=source_table('ladder-rules.csv').query("n==50 and tolerance=='historical'")
    strong=source_table('ladder-tolerance-aware.csv').query("n==50 and rule=='history, tolerance-aware'")
    meta=[('historical','historical'),('quarter-early','quarter-early'),('quarter-late','quarter-late'),('equal','equal'),('shifted','shifted'),('prior only','prior only')]
    records=[]; pilot_log=[]; qc=[]; pilot_audit=[]
    for ai,name in enumerate(cm.ACQUISITIONS):
        tracks=cm.population(name);ids=cm.split(sorted(tracks),FRACTIONS);zp,zg,zd=[cm.complex_matrix(tracks,k,79) for k in ids]
        for origin in cm.ORIGINS:
            gold=cm.dense_line(zg,origin)['slope']; lines=[cm.dense_line(cm.complex_matrix(cm.population(p),sorted(cm.population(p)),79),origin) for p in cm.ACQUISITIONS if p!=name]
            tol={m:max(cm.required_tolerance(line['angle'],(0,m,72),line['slope']) for line in lines) for m in MIDDLE}
            snap=snapshot_choices(zp,origin,ai,tol)
            source=baseline[(baseline.acquisition==name)&(baseline.origin==origin)].set_index('rule'); st=strong[(strong.acquisition==name)&(strong.origin==origin)].iloc[0]
            orig=source.loc['snapshot pilot']; early=sum(v for m,v in snap.items() if m<36)/200
            pilot_audit.append(dict(acquisition=name,start_min=5*origin,original_early=orig.share_early_middle,recomputed_early=early,original_frames=orig.middle_frames,recomputed_frames=' '.join(str(m) for m in sorted(snap))))
            for m,cnt in snap.items():pilot_log.append(dict(acquisition=name,origin_min=5*origin,middle_frame=m,pilots=cnt,weight=cnt/200))
            choices={k:Counter(map(int,source.loc[a].middle_frames.split())) for k,a in meta}; choices['history tolerance-aware']=Counter([int(st.middle_frame)]);choices['snapshot pilot']=snap
            mids=sorted(set.union(*(set(v) for v in choices.values())))
            for n in [30,50]:
                draw=cm.destructive_draws(np.random.default_rng(cm.seed(3,ai,origin,n,1)),len(zd),TRIALS,n)
                first,last=[cm.wald_arcs(zd[draw[:,j],origin+f]) for j,f in [(0,0),(2,72)]]; vals={}
                for m in mids:
                    frames=(0,m,72);mid=cm.wald_arcs(zd[draw[:,1],origin+m]);cs=np.column_stack([first[0],mid[0],last[0]]); rs=np.column_stack([first[1],mid[1],last[1]]);exp=np.minimum(np.pi/2,rs+np.deg2rad(tol[m]))
                    ev=intervals(cs,exp,frames,gold); ref=cm.evaluate(cs,rs,frames,gold,tol[m]);assert np.array_equal(ev[:,0].astype(bool),ref[:,0]);assert np.array_equal(ev[:,1].astype(bool),ref[:,3]);
                    q,w,h=interval_summary(cs[:12],exp[:12],np.array(frames)/12); assert np.allclose(w,ev[:12,4]) and np.allclose(h,ev[:12,5]) and np.array_equal(q>1,ev[:12,2])
                    vals[m]=ev.mean(0)
                for rule,counts in choices.items():
                    if n==30 and rule not in ('snapshot pilot','quarter-early','quarter-late','equal','prior only'):continue
                    z=np.average([vals[m] for m in counts],axis=0,weights=list(counts.values())); cost=60 if rule=='snapshot pilot' else 0
                    records.append(dict(acquisition=name,start_min=5*origin,rule=rule,pilot_cells=cost,cells_per_visit=n,total_target_cells=3*n+cost,reference_slope=gold,n_replays=TRIALS,**dict(zip(METRICS,z))))
                    if n==50:
                        target=st.kept_excl_both if rule=='history tolerance-aware' else source.loc[rule].kept_excl_both
                        delta=z[1]-target;qc.append(dict(acquisition=name,start_min=5*origin,rule=rule,joint_recomputed=z[1],joint_archived=target,difference=delta)); assert rule=='snapshot pilot' or abs(delta)<1e-8,(name,origin,rule,delta)
        print('completed',name,flush=True)
    d=pd.DataFrame(records);d.to_csv(HERE/'rpe-whole-sets.csv',index=False,float_format='%.10g');pd.DataFrame(pilot_log).to_csv(HERE/'rpe-pilot-choices.csv',index=False)
    pd.DataFrame(pilot_audit).to_csv(HERE/'rpe-pilot-audit.csv',index=False)
    g=d.groupby(['start_min','rule','cells_per_visit','pilot_cells','total_target_cells'])[METRICS].median().reset_index();g.to_csv(HERE/'rpe-summary.csv',index=False,float_format='%.10g')
    paired_summary(d)
    plot_confirmed_results(d,g)
    return g

if __name__=='__main__':
    run()
