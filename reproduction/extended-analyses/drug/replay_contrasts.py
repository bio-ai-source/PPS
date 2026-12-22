"""Cross-acquisition drug/control contrast on one 30–90 min post-mitotic window."""
import hashlib
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
sys.path[:0] = [str(PAPER/"rpe1-biology"), str(PAPER/"rpe1-reproduction"), str(PAPER/"drug-robustness")]
import common as cm
from drug_robustness import bootstrap_t_arcs
from replay import accepts

RATES = np.arange(-90,90.001,.5)
NTEST = 1000

def load():
    groups = cm.load_groups()
    control = groups["0303"]
    ids = sorted(control, key=lambda x: hashlib.sha256(("drug-difference:"+x).encode()).digest())
    result = {"0303": cm.complex_matrix([control[k] for k in ids], 13, 6)}
    for label, keys in (("control_A", ids[:179]), ("control_B", ids[179:])):
        result[label] = cm.complex_matrix([control[k] for k in keys],13,6)
    for batch in ("0304","0305"):
        result[batch] = cm.complex_matrix([v for k,v in groups["drug"].items() if k.startswith(batch)],13,6)
    return result

def rate(z):
    c=z-z.mean(axis=0)
    return cm.axial_slope((c*c).mean(0), (abs(c)**2).mean(0))

def middle(z):
    q = cm.per_cell_information(z)
    scores=[]
    for j in range(2,11):
        idx=np.array([0,j,12]); w=q[idx]
        scores.append((w.sum()-abs(np.exp(2j*np.deg2rad(10)*idx/12)@w))/2)
    return 2+int(np.argmax(scores))

def unit_moments(values):
    c=values-values.mean(axis=1,keepdims=True)
    return np.mean(c*c,axis=1)/np.maximum(np.mean(abs(c)**2,axis=1),1e-15)

def estimate(moments, slots):
    weights=np.exp(-2j*np.deg2rad(RATES)[None,:]*np.array(slots)[:,None]/12.)
    return RATES[np.argmax(abs(np.column_stack(moments)@weights),axis=1)]

def arm(z, n, j, order, seed, sets=True):
    slots=(0,j,12)
    summaries=[]; centers=[]; radii=[]
    for slot,f in enumerate(slots):
        rows=order[:,slot,:]
        values=z[rows, f]
        summaries.append(unit_moments(values))
        if sets:
            with np.errstate(divide="ignore",invalid="ignore"):
                ang,w=bootstrap_t_arcs(values,alpha=.05/6,resamples=599,chunk=32,
                                       rng=np.random.default_rng(seed+slot))
            centers.append(ang);radii.append(w)
    if not sets:
        return estimate(summaries,slots)
    masks=[]
    for start in range(0,len(order),128):
        select=slice(start,start+128)
        masks.append(accepts(np.column_stack(centers)[select],np.column_stack(radii)[select],
                             np.array(slots)/12,np.deg2rad(RATES)))
    return estimate(summaries,slots), np.concatenate(masks)

def contrasts(t,c,difference):
    k=int(np.rint(difference/.5))
    if k>0: return (t[:,k:] & c[:,:-k]).any(axis=1)
    if k<0: return (t[:,:k] & c[:,-k:]).any(axis=1)
    return (t & c).any(axis=1)

def bounds(mask):
    ok=mask.any(axis=1)
    return np.where(ok,RATES[mask.argmax(axis=1)],np.nan), np.where(ok,RATES[::-1][mask[:,::-1].argmax(axis=1)],np.nan)

def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    primary = results[(results.n_treated==10) & (results.n_control==10)]
    fig,(a,b)=plt.subplots(1,2,figsize=(7.3,2.65),layout="constrained")
    for offset,(batch,color) in enumerate((("0305","#125e76"),("0304","#ba5b3b"))):
        frame=primary[primary.evaluation==batch].set_index("rule").loc[["Equal","Early","Late","PPS"]]
        pos=np.arange(4)+(offset-.5)*.2
        for ax,col in [(a,"mae"),(b,"calibrated_joint_sign")]:
            scale=1 if col=="mae" else 100
            ax.scatter(pos,scale*frame[col],color=color,marker=["o","s"][offset],s=32,
                       label="Evaluate "+batch)
        b.scatter(pos,100*frame.joint_sign,facecolors="none",edgecolors=color,s=34,marker=["o","s"][offset])
    for ax,label in ((a,"a"),(b,"b")):
        ax.set_xticks(range(4),["Equal","Early","Late","PPS"]);ax.set_xlim(-.4,3.4)
        ax.grid(False);ax.spines[["top","right"]].set_visible(False)
        ax.text(-.17,1.04,label,transform=ax.transAxes,weight="bold")
    a.set_ylabel("Mean absolute error (°/h)");b.set_ylabel("Joint sign success (%)")
    a.legend(fontsize=7,loc="best",frameon=False);b.set_ylim(-1,10)
    fig.savefig(HERE/"common-window-drug.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def main():
    z=load(); seed=41203; rng=np.random.default_rng(seed)
    z["pooled"] = np.vstack([z["0304"],z["0305"]])
    boots={}
    for name in ("0304","0305","pooled","control_A","control_B","0303"):
        count=cm.bootstrap_counts(rng,len(z[name]),2000)
        moments,spreads=cm.weighted_moments(z[name],count)
        boots[name]=cm.axial_slope(moments,spreads)
    refs=[]
    for batch in ("0304","0305","pooled"):
        for control in ("control_A","control_B","0303"):
            low,high=np.quantile(boots[batch]-boots[control],[.025,.975])
            refs.append(dict(treated=batch,control=control,treated_tracks=len(z[batch]),control_tracks=len(z[control]),
                        treated_rate=rate(z[batch]),control_rate=rate(z[control]),difference=rate(z[batch])-rate(z[control]),ci_low=low,ci_high=high))
    pd.DataFrame(refs).to_csv(HERE/"common-window-references.csv",index=False)
    summaries=[]; comparisons=[]
    for fold,(tr,ev) in enumerate((("0304","0305"),("0305","0304"))):
        target=rate(z[ev])-rate(z["control_B"])
        pilot_ref=rate(z[tr])-rate(z["control_A"])
        choices={"PPS":middle(z[tr]),"Equal":6,"Early":3,"Late":9}
        for bi,(nt,nc) in enumerate(((6,6),(8,8),(10,10),(10,50))):
            local=np.random.default_rng(seed+1000*(fold+1)+10*bi)
            orders={}
            for name,num in ((tr,nt),("control_A",nc),(ev,nt),("control_B",nc)):
                ranks=local.random((NTEST,len(z[name]))).argsort(axis=1)
                orders[name]=ranks[:,:3*num].reshape(NTEST,3,num)
            err={}
            for key,j in choices.items():
                seed_test=seed+100000*(fold+1)+1000*bi
                pilot = (arm(z[tr],nt,j,orders[tr],0,False) -
                         arm(z["control_A"],nc,j,orders["control_A"],0,False))
                qt=np.quantile(pilot-pilot_ref,[.025,.975])
                rt,at=arm(z[ev],nt,j,orders[ev],seed_test)
                rc,ac=arm(z["control_B"],nc,j,orders["control_B"],seed_test+10)
                point=rt-rc; lo_cal,hi_cal=point-qt[1],point-qt[0]
                cal_kept=(lo_cal<=target)&(target<=hi_cal)
                lo_t,hi_t=bounds(at);lo_c,hi_c=bounds(ac)
                lo=lo_t-hi_c;hi=hi_t-lo_c
                retained=contrasts(at,ac,target);err[key]=abs(point-target)
                summaries.append(dict(training=tr,evaluation=ev,control="control_B",rule=key,middle_min=30+5*j,
                    n_treated=nt,n_control=nc,reference=target,replays=NTEST,mae=err[key].mean(),
                    bias=(point-target).mean(),rmse=np.sqrt(np.mean((point-target)**2)),
                    reference_retention=retained.mean(),joint_sign=np.mean(retained & (lo>0)),
                    joint_far=np.mean(retained & ~contrasts(at,ac,target-60) & ~contrasts(at,ac,target+60)),
                    median_hull_width=np.nanmedian(hi-lo),calibrated_retention=cal_kept.mean(),
                    calibrated_joint_sign=(cal_kept & (lo_cal>0)).mean(),calibrated_width=np.mean(hi_cal-lo_cal)))
            for key in ("Equal","Early","Late"):
                delta=err["PPS"]-err[key]
                comparisons.append(dict(training=tr,evaluation=ev,n_treated=nt,n_control=nc,comparator=key,
                                 delta_mae=delta.mean(),paired_mcse=delta.std(ddof=1)/np.sqrt(NTEST)))
    pd.DataFrame(summaries).to_csv(HERE/"common-window-replay.csv",index=False)
    pd.DataFrame(comparisons).to_csv(HERE/"common-window-comparisons.csv",index=False)
    plot(pd.DataFrame(summaries))
    primary=pd.DataFrame(summaries).query('n_treated==10 and n_control==10')
    print(primary[['training','evaluation','rule','middle_min','reference','mae','reference_retention','joint_sign','calibrated_retention','calibrated_joint_sign']].to_string(index=False))

if __name__=="__main__": main()
