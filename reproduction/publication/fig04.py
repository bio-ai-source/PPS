"""Figure 4. Compare timed and allocated designs in confirmatory Gaussian runs.

Run python fig04.py OUTPUT_DIRECTORY. Data are read from the original
confirmatory CSVs. Panels a and b share rows, so each schedule lines up with
its errors and its paired comparisons. Panel c shows every simulated trial at
50 cells per visit (data/Figure-04c-trials.csv.gz).
"""
from style import *
from ast import literal_eval
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

H=183
DATA=ROOT/"design-benchmark"/"results"
DAMPING=(.35,.9,1.6)
BUDGET=(400,1600,6400)  # nominal cells per visit; total is 4 times this
ALLOC="PPS-risk (LE) + allocation"
RULES=[
    ("Equal spacing","Equal visits"),
    ("Window, reflected","Classical mirror"),
    ("Window, short gap first","Classical window"),
    ("Geometric","Saunders geometric"),
    ("PowerCHORD","PowerCHORD"),
    ("Robust PPS-risk","Robust PPS-risk (MSE, ZZ)"),
    ("PPS-risk + allocation",ALLOC),
]
RPE=[
    ("Equal","Equal visits",SLATE,"s",(0,(3,1.7))),
    ("Shifted","Shifted (2 h 35 min)",ORANGE,"D","-"),
    ("Geometric","Saunders geometric",BLUE,"^",(0,(5,1.6,1,1.6))),
    ("PPS-risk","PPS-risk (LE)",TEAL,"o","-"),
]
GREY=["#C3CFD6","#8799A4","#3F5561"]   # decay rate, light to dark
GREEN=["#8CCBC2","#36A093","#00574F"]
# One event in 5,000 trials is 0.02%. This monotone scale includes zero.
COUNT=(lambda y: np.log10(1+np.clip(y,-.01999,None)/.02), lambda z: .02*(10**z-1))
SIGNED=(lambda y: np.sign(y)*np.log10(1+np.abs(y)/.02), lambda z: np.sign(z)*.02*(10**np.abs(z)-1))


def label(fig,x,y,s,c=INK,sz=7.5,b=False,ha="left",**kw):
    return fig.text(x/180,1-y/H,s,color=c,fontsize=sz,weight="bold" if b else "normal",ha=ha,va="center",**kw)


def draw_top(fig):
    panel(fig,2,3.5,"a","Four visits with 6,400 cells")
    panel(fig,123,3.5,"b","Paired comparisons")
    row,y0=7.5,18.6
    n=len(RULES)
    fig.add_artist(Rectangle((1/180,1-(y0+7*row)/H),120.5/180,2*row/H,fc=MINT,ec="none",zorder=-3,transform=fig.transFigure))
    label(fig,2,15.2,"Sampling rule",SLATE)
    label(fig,49.5,10.3,"Visit time",b=True,ha="center")
    for x,s in zip([38,49.5,61],["0","0.5","1"]):
        label(fig,x,15.2,s,SLATE,7.2,ha="center")
    label(fig,80,10.3,"Large errors (%)",b=True,ha="center")
    label(fig,108.5,10.3,"Mean squared error",b=True,ha="center")
    fig.legend(handles=[Line2D([],[],ls="none",marker="o",ms=4.4,color=c,label=f"{d:.2f}") for c,d in zip(GREY,DAMPING)],
               ncol=3,loc="center",bbox_to_anchor=(97/180,1-15.2/H),fontsize=7.2,handletextpad=.1,columnspacing=.9,borderaxespad=0)
    label(fig,80.6,15.2,"λ",SLATE,7.6,True,ha="right")
    glyph=axes(fig,36.5,y0,26,n*row)
    glyph.set(xlim=(-1.5/23,1+1.5/23),ylim=(n-.5,-.5))
    glyph.set_axis_off()
    le=axes(fig,67,y0,26,n*row)
    ms=axes(fig,97,y0,23,n*row)
    le.set_xscale("function",functions=COUNT)
    le.set(xlim=(-.006,60))
    le.set_xticks([0,.1,1,10],["0","0.1","1","10"])
    ms.set(xscale="log",xlim=(.013,40))
    ms.set_xticks([.1,1,10],["0.1","1","10"])
    for ax in le,ms:
        ax.set(ylim=(n-.5,-.5),yticks=[])
        ax.patch.set_alpha(0)
        ax.spines["left"].set_visible(False)
        ax.minorticks_off()
        ax.tick_params(axis="x",labelsize=7.2)
    perf=pd.read_csv(DATA/"confirm-performance.csv").query("cells_per_visit == 1600")
    table=[]
    for i,(name,rule) in enumerate(RULES):
        ss=perf[perf.rule==rule].sort_values("damping")
        assert np.allclose(ss.damping,DAMPING) and np.all(ss.trials==5000)
        assert ss.schedule.nunique()==ss.counts.nunique()==1
        ticks=np.array([0,*literal_eval(ss.schedule.iloc[0]),24])/24
        counts=np.array(literal_eval(ss.counts.iloc[0]))
        assert counts.sum()==6400
        pps=i>=5
        label(fig,2,y0+(i+.5)*row,name,TEAL if pps else INK,7.6,pps)
        glyph.plot([0,1],[i,i],color="#AABDC5",lw=1.1,zorder=1)
        glyph.scatter(ticks,np.repeat(i,4),s=counts*(5.8**2/1600),color=TEAL if pps else SLATE,lw=0,zorder=3,clip_on=False)
        shades=GREEN if pps else GREY
        table.append(np.r_[100*ss.large_error_rate,ss.mse])
        for ax,value in [(le,100*ss.large_error_rate.to_numpy()),(ms,ss.mse.to_numpy())]:
            ax.plot([value.min(),value.max()],[i,i],color=shades[0],lw=2.4,solid_capstyle="round",zorder=2,clip_on=False)
            # Symbols closer than one diameter separate vertically by decay rate.
            place=ax.transData.transform(np.c_[value,np.zeros(3)])[:,0]/fig.dpi*25.4
            for j in range(3):
                near=np.flatnonzero(np.abs(place-place[j])<1.5)
                ax.plot(value[j],i+.24*(near.tolist().index(j)-(len(near)-1)/2),
                        "o",ms=5,color=shades[j],mec="white",mew=.5,zorder=4,clip_on=False)
    table=np.array(table)
    # Lowest large-error rate at the working and fastest decay; lowest MSE likewise.
    assert (table[:,[1,2,4,5]].argmin(axis=0)==6).all()
    allocated=perf[(perf.rule==ALLOC)].iloc[0]
    counts=literal_eval(allocated.counts)
    label(fig,2,y0+n*row+4.6,"Dot area, cells per visit",SLATE,7.2)
    label(fig,2,y0+n*row+8.8," / ".join(f"{c:,}" for c in counts),TEAL,7.4,True)

    pair=pd.read_csv(DATA/"confirm-paired-contrasts.csv")
    pair=pair[pair.pps_rule==ALLOC]
    ax=axes(fig,142,y0,24,5*row)
    ax.patch.set_alpha(0)
    ax.set_xscale("function",functions=SIGNED)
    ax.set(xlim=(-60,.09),ylim=(4.5,-.5),yticks=[])
    ax.set_xticks([-10,-1,-.1,0],["−10","−1","−0.1","0"])
    ax.minorticks_off()
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x",labelsize=7.2)
    ax.axvline(0,color=INK,lw=.9,zorder=1)
    ax.set_xlabel("Change in large errors\n(percentage points)")
    total=np.zeros(3,int)
    for i,(name,rule) in enumerate(RULES[:5]):
        ss=pair[pair.baseline==rule]
        assert len(ss)==9
        wins=ties=losses=0
        for j,d in enumerate(DAMPING):
            for k,b in enumerate(BUDGET):
                r=ss[np.isclose(ss.damping,d)&(ss.cells_per_visit==b)].iloc[0]
                v,half=100*r.large_error_difference,196*r.large_error_mcse
                y=i+(j-1)*.255+(k-1)*.075
                win=v+half<0
                wins+=win; losses+=v-half>0; ties+=(v-half<=0<=v+half)
                ax.plot([v-half,min(v+half,.08)],[y,y],color=GREEN[j],lw=.7,zorder=2)
                ax.plot(v,y,"o",ms=[2.7,3.7,4.7][k],mfc=GREEN[j] if win else "white",mec="white" if win else GREEN[j],
                        mew=.4 if win else .8,zorder=4,clip_on=False)
        total+=[wins,ties,losses]
        short={"Equal spacing":"Equal","Window, reflected":"Reflected","Window, short gap first":"Short gap",
               "Geometric":"Geometric","PowerCHORD":"PowerCHORD"}[name]
        label(fig,140.2,y0+(i+.5)*row,short,INK,7.4,ha="right")
        label(fig,173.2,y0+(i+.5)*row,f"{wins} / {ties} / {losses}",INK,7.4,ha="center")
        if i%2:
            fig.add_artist(Rectangle((123/180,1-(y0+(i+1)*row)/H),56/180,row/H,fc="#F3F6F8",ec="none",zorder=-3,transform=fig.transFigure))
    assert list(total)==[31,14,0]
    label(fig,154,10.3,"31 wins, 14 ties, 0 losses",TEAL,7.6,True,ha="center")
    label(fig,173.2,15.2,"W / T / L",SLATE,7.2,ha="center")
    fig.legend(handles=[Line2D([],[],ls="none",marker="o",ms=m,mfc=SLATE,mec="none",label=f"{4*b:,}") for m,b in zip([2.7,3.7,4.7],BUDGET)],
               ncol=3,loc="center right",bbox_to_anchor=(167.2/180,1-15.2/H),fontsize=7.2,handletextpad=.05,columnspacing=.7,
               borderaxespad=0,borderpad=0)
    fig.legend(handles=[Line2D([],[],ls="none",marker="o",ms=4.2,mfc=GREEN[1],mec="none",label="Win"),
                        Line2D([],[],ls="none",marker="o",ms=4.2,mfc="white",mec=GREEN[1],mew=.8,label="Tie")],
               ncol=2,loc="center",bbox_to_anchor=(154/180,1-(y0+5*row+13.6)/H),fontsize=7.2,handletextpad=.1,columnspacing=1,borderaxespad=0,borderpad=0)


def draw_trials(fig):
    panel(fig,2,85.5,"c","Estimated versus true rate at 50 cells per visit, with large-error frequency")
    trials=pd.read_csv(Path(__file__).parent/"data"/"Figure-04c-trials.csv.gz")
    perf=pd.read_csv(DATA/"confirm-config-b-performance.csv").query("cells_per_visit == 50").set_index("rule")
    assert len(trials)==5000
    side=30
    for i,(name,rule,color,marker,_) in enumerate(RPE):
        x=15+i*42.4
        middle=int(perf.loc[rule].middle_frame*5)
        hr,minute=divmod(middle,60)
        when=f"{hr} h" if minute==0 else (f"{hr} h {minute} min" if hr else f"{minute} min")
        label(fig,x,92.2,name,color,7.8,True)
        label(fig,x+side,92.2,when,color,7.4,ha="right")
        line=axes(fig,x,94.4,side,3.4)
        line.set(xlim=(-.15,6.15),ylim=(-1,1))
        line.set_axis_off()
        line.plot([0,6],[0,0],color="#AABDC5",lw=1.1)
        line.plot([0,middle/60,6],[0]*3,ls="none",marker=marker,ms=5.2,color=color,mec="white",mew=.4,clip_on=False)
        ax=axes(fig,x,99,side,side)
        ax.set_aspect("equal")
        ax.fill_between([-90,90],[-120,60],[-60,120],color=MINT,lw=0,zorder=0)
        error=np.abs(trials[name]-trials.truth_deg_h)>=30
        rate=100*error.mean()
        assert np.isclose(rate/100,perf.loc[rule].large_error_rate)
        ax.scatter(trials.truth_deg_h[~error],trials[name][~error],s=1.5,color=TEAL,lw=0,rasterized=True,zorder=3)
        ax.scatter(trials.truth_deg_h[error],trials[name][error],s=1.5 if i==0 else 3.2,color=ORANGE,lw=0,rasterized=True,zorder=4)
        ax.set(xlim=(-90,90),ylim=(-90,90),xlabel="True rate (°/h)")
        ax.set_xticks([-90,-30,30,90],["−90","−30","30","90"])
        ax.set_yticks([-90,-30,30,90],["−90","−30","30","90"])
        if i==0:
            ax.set_ylabel("Estimated rate (°/h)",labelpad=1)
        else:
            ax.set_yticklabels([])
        text=f"{rate:.1f}%" if rate>10 else (f"{rate:.2f}%" if rate else "0%")
        label(fig,x+side+1.6,96.1,text,ORANGE if rate else TEAL,7.8,True)


def draw_lower(fig):
    panel(fig,2,143.5,"d","Large errors by cell count")
    panel(fig,92,143.5,"e","Mean squared error by cell count")


def draw_budget(fig,y):
    d=axes(fig,15,y,47,26)
    e=axes(fig,106,y,46,26)
    perf=pd.read_csv(DATA/"confirm-config-b-performance.csv")
    d.set_yscale("function",functions=COUNT)
    d.set_yticks([0,.1,1,10,100],["0","0.1","1","10","100"])
    d.set(ylim=(-.008,125),ylabel="Errors ≥ 30°/h (%)")
    e.set(yscale="log",ylim=(.075,2e4),ylabel="MSE ((°/h)²)")
    e.set_yticks([.1,10,1000],["0.1","10","10³"])
    for ax in d,e:
        ax.set_xscale("log",base=2)
        ax.set(xlim=(21.5,116),xlabel="Cells per visit")
        ax.set_xticks([25,50,100],["25","50","100"])
        ax.minorticks_off()
    ends_d={0:67,1:.44,2:.055,3:0}
    ends_e={0:6000,1:28,2:1.9,3:.38}
    for i,(name,rule,color,marker,style) in enumerate(RPE):
        ss=perf[perf.rule==rule].sort_values("cells_per_visit")
        assert np.all(ss.trials==5000) and ss.middle_frame.nunique()==1
        weight="bold" if i==3 else "normal"
        for ax,ends in [(d,ends_d),(e,ends_e)]:
            # Symmetric display offsets in log cell count separate coincident
            # symbols at 100 cells. Numerical inputs are unchanged.
            x=ss.cells_per_visit.to_numpy()*2**([0.,0.,-.055,.055][i])
            if ax is d:
                val,low,high=(100*ss[c].to_numpy() for c in ("large_error_rate","wilson_low","wilson_high"))
            else:
                val=ss.mse_deg2_h2.to_numpy()
                half=1.96*ss.mse_mcse.to_numpy()
                low,high=val-half,val+half
            ax.errorbar(x,val,yerr=np.maximum(0,np.vstack((val-low,high-val))),color=color,
                        ls=style,lw=1.6 if i==3 else 1.18,marker=marker,ms=4.8,
                        capsize=2.1,capthick=.78,elinewidth=.8,mew=.5,mec="white",zorder=3+i)
            ax.text(121,ends[i],name,color=color,fontsize=7.4,weight=weight,ha="left",va="center")
    floor=pd.read_csv(DATA/"config-b-lower-bound-floor.csv")
    e.fill_between(floor.cells_per_visit,.075,floor.floor_mse_deg2_h2,color=MINT,lw=0,zorder=1)
    e.plot(floor.cells_per_visit,floor.floor_mse_deg2_h2,color=SLATE,lw=.85,ls=(0,(2,1.5)),zorder=2)
    e.text(25.6,.21,"Ziv–Zakai floor",ha="left",va="center",fontsize=7,color=INK)


def main():
    fig=canvas(H)
    draw_top(fig)
    draw_trials(fig)
    draw_lower(fig)
    draw_budget(fig,147.8)
    save(fig,4)


if __name__=="__main__":
    main()
