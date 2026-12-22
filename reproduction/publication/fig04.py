"""Figure 4. Compare timed and allocated designs in confirmatory Gaussian runs.

Run python fig04.py OUTPUT_DIRECTORY. Data are read from the original
confirmatory CSVs. The allocation and timing strips use the design table, and
the outcome grids show the individual paired comparisons behind each count.
"""
from style import *
from ast import literal_eval
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap

DATA=ROOT/"design-benchmark"/"results"
DAMPING=(.35,.9,1.6)
BUDGET=(400,1600,6400)  # nominal cells per visit; total is 4 times this
RULES=[
    ("Equal spacing","Equal visits"),
    ("Window, reflected","Classical mirror"),
    ("Window, short gap first","Classical window"),
    ("Geometric","Saunders geometric"),
    ("PowerCHORD","PowerCHORD"),
    ("Robust PPS-risk","Robust PPS-risk (MSE, ZZ)"),
    ("PPS-risk + allocation","PPS-risk (LE) + allocation"),
]
RPE=[
    ("Equal","Equal visits",SLATE,"s",(0,(3,1.7))),
    ("Shifted","Shifted (2 h 35 min)",ORANGE,"D","-"),
    ("Geometric","Saunders geometric",BLUE,"^",(0,(5,1.6,1,1.6))),
    ("PPS-risk","PPS-risk (LE)",TEAL,"o","-"),
]
HEAT=LinearSegmentedColormap.from_list("relative",["#F4F7F8","#F7EBDD","#F4C69D","#D78258","#96482C"])
WIN,TIE,LOSS=TEAL,"#CCD9E0",ORANGE


def draw_top(fig):
    panel(fig,2,3.5,"a","Four visits with 6,400 cells")
    panel(fig,124,3.5,"b","Paired comparisons")
    ax=axes(fig,0,0,180,90)
    ax.set(xlim=(0,180),ylim=(90,0))
    ax.set_axis_off()

    def text(x,y,s,c=INK,sz=7.5,b=False,ha="center"):
        return ax.text(x,y,s,color=c,fontsize=sz,weight="bold" if b else "normal",
                       ha=ha,va="center",linespacing=1.05)

    def block(x,y,w,h,c):
        ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,color=c,lw=0))

    def line(x0,x1,y,c=GRID,lw=.55):
        ax.plot([x0,x1],[y,y],color=c,lw=lw)

    # The same row labels serve the 6,400-cell comparison and paired grids.
    text(2,12.5,"Sampling rule",b=True,ha="left")
    for x in [60,91.5]:
        text(x,14.9,"λ",c=SLATE,b=True)
    text(44.8,10.4,"Visit time",b=True)
    for x,s in zip([33.3,44.8,56.3],["0","0.5","1"]):
        text(x,14.9,s,SLATE)
    xcols=np.array([66,75.9,85.8,97.3,107.2,117.1])
    for x,title in zip([xcols[1],xcols[4]],["Large errors (%)","Mean squared error"]):
        text(x,10.4,title,b=True)
    for x,d in zip(xcols,DAMPING*2):
        text(x,14.9,f"{d:.2f}",SLATE)
    text(151.3,10.4,"PPS-risk + allocation",TEAL,7.5,True)
    text(151.3,14.9,"Large errors (vs. baseline)",SLATE,7.1)

    perf=pd.read_csv(DATA/"confirm-performance.csv").query("cells_per_visit == 1600")
    mat=[]
    ys=22.5+8.7*np.arange(len(RULES))
    for i,((label,rule),y) in enumerate(zip(RULES,ys)):
        ss=perf[perf.rule==rule].sort_values("damping")
        assert np.allclose(ss.damping,DAMPING) and np.all(ss.trials==5000)
        assert ss.schedule.nunique()==ss.counts.nunique()==1
        ticks=[0,*literal_eval(ss.schedule.iloc[0]),24]
        counts=np.array(literal_eval(ss.counts.iloc[0]))
        assert counts.sum()==6400
        mat.append(np.r_[100*ss.large_error_rate.to_numpy(),ss.mse.to_numpy()])
        if i==5:
            block(30.5,y+4.35,58,17.15,MINT)
        text(2,y,label,TEAL if i>=5 else INK,7.6,i>=5,"left")
        line(33.3,56.3,y,"#AABDC5",1.1)
        # Scatter diameter in points is proportional to sqrt(cell count).
        ax.scatter(33.3+23*np.array(ticks)/24,np.repeat(y,4),s=counts*(5.8**2/1600),
                   marker="o",fc=TEAL if i>=5 else SLATE,ec="none",zorder=4)
        if i<4:
            line(2,59.2,y+4.35)
            line(124.9,177.8,y+4.35)
    mat=np.array(mat)
    baseline=mat.min(axis=0)
    offset=np.r_[np.repeat(.05,3),np.zeros(3)]
    shade=np.clip(np.log10((mat+offset)/(baseline+offset))/2,0,1)
    for i,y in enumerate(ys):
        for j,x in enumerate(xcols):
            top=mat[i,j]==baseline[j]
            u=mat[i,j]
            if j<3:
                label=f"{u:.2f}" if u<10 else f"{u:.1f}"
            else:
                label=f"{u:.3f}" if u<1 else (f"{u:.2f}" if u<10 else f"{u:.1f}")
            block(x,y,9.52,8.28,MINT if top else HEAT(shade[i,j]))
            text(x,y,label,TEAL if top else ("white" if shade[i,j]>.78 else INK),7.6,top)
    line(2,59.2,18)
    line(124.9,177.8,18)
    text(2,82.5,"Dot area shows cells per visit",ha="left",c=SLATE)
    text(2,87,"Allocation",ha="left",b=True,c=TEAL)
    text(18.5,87,"  /  ".join(f"{n:,}" for n in counts),ha="left",c=INK)
    block(63.3,82.5,4.3,3.2,MINT)
    text(66.9,82.5,"Column minimum",ha="left",c=TEAL,b=True)
    text(61.4,87,"Ratio to minimum",ha="left",c=SLATE)
    xx=np.linspace(90.2,111.2,111)
    for j,x in enumerate(xx):
        block(x,87,.26,2.6,HEAT(j/(len(xx)-1)))
    text(89.0,87,"1×",ha="right",c=SLATE)
    text(112.5,87,"≥100×",ha="left",c=SLATE)

    # Each 3 x 3 grid corresponds to one comparator, with damping increasing
    # downwards and total cell budget increasing from left to right.
    comp=pd.read_csv(DATA/"confirm-paired-contrasts.csv")
    cx,diff,se=140.5,"large_error_difference","large_error_mcse"
    pps=RULES[6][1]
    tot=np.zeros(3,int)
    for (_,base),y in zip(RULES[:5],ys):
        sub=comp[(comp.pps_rule==pps)&(comp.baseline==base)]
        assert len(sub)==9
        outcomes=np.zeros(3,int)
        for j,d in enumerate(DAMPING):
            for q,n in enumerate(BUDGET):
                r=sub[(sub.cells_per_visit==n)&np.isclose(sub.damping,d)].iloc[0]
                state=0 if r[diff]+1.96*r[se]<0 else 2 if r[diff]-1.96*r[se]>0 else 1
                outcomes[state]+=1
                block(cx+(q-1)*2.55,y+(j-1)*2.55,2.22,2.22,(WIN,TIE,LOSS)[state])
        tot+=outcomes
        text(cx+16.5,y," / ".join(map(str,outcomes)),INK,7.8)
    assert tot.sum()==45 and tot[2]==0
    text(151.3,68,"31 wins  ·  14 ties  ·  0 losses",TEAL,8.2,True)
    line(124.9,177.8,61.7)
    text(151.3,73,"All 45 paired comparisons",c=SLATE)
    for x,s,c in [(129,"Win",WIN),(145,"Tie",TIE),(160,"Loss",LOSS)]:
        block(x,78.5,2.6,2.6,c)
        text(x+2.7,78.5,s,ha="left")
    text(151.3,84.9,"λ increases ↓      Cell budget increases →",sz=7.35,c=SLATE)


def draw_lower(fig):
    panel(fig,2,95,"c","RPE1-calibrated timing")
    panel(fig,61.5,95,"d","Large errors")
    panel(fig,121.5,95,"e","Mean squared error")
    c=axes(fig,18.2,102,39,36)
    d=axes(fig,75.8,102,40,36)
    e=axes(fig,135.7,102,41,36)
    perf=pd.read_csv(DATA/"confirm-config-b-performance.csv")
    c.set(xlim=(-.2,6.2),ylim=(-.47,3.6),yticks=[],xticks=np.arange(7),xlabel="Time from window start (h)")
    c.spines["left"].set_visible(False)
    c.axvspan(0,1,color=MINT,lw=0,zorder=0)
    c.axvline(1,lw=.65,color=TEAL,ls=(0,(2,2)),zorder=0)
    c.text(.5,3.82,"First gap <1 h",color=TEAL,fontsize=7.25,ha="center",va="center")
    # One event in 5,000 trials is 0.02%. This monotone scale explicitly
    # includes zero while keeping the small event fractions distinguishable.
    d.set_yscale("function",functions=(lambda y: np.log10(1+np.clip(y,-.01999,None)/.02),
                                      lambda z: .02*(10**z-1)))
    d.set_yticks([0,.1,1,10,100],["0","0.1","1","10","100"])
    d.set(ylim=(-.008,125),ylabel="Errors ≥ 30°/h (%)")
    e.set(yscale="log",ylim=(.075,2e4),ylabel="MSE ((°/h)²)")
    e.set_yticks([.1,1,10,100,1000,10000],["0.1","1","10","10²","10³","10⁴"])
    for ax in d,e:
        ax.set_xscale("log",base=2)
        ax.set(xlim=(21.5,116),xlabel="Cells per visit")
        ax.set_xticks([25,50,100],["25","50","100"])
        ax.minorticks_off()
        ax.grid(axis="y",color=GRID,lw=.5)
    for i,(label,rule,color,marker,style) in enumerate(RPE):
        ss=perf[perf.rule==rule].sort_values("cells_per_visit")
        assert np.all(ss.trials==5000) and ss.middle_frame.nunique()==1
        middle=ss.middle_frame.iloc[0]*5
        hr,minute=divmod(int(middle),60)
        time_label=f"{hr} h" if minute==0 else (f"{hr} h {minute} min" if hr else f"{minute} min")
        y=3-i
        weight="bold" if i==3 else "normal"
        c.text(-.36,y,label,ha="right",va="center",weight=weight,color=color,fontsize=7.6)
        c.plot([0,6],[y,y],lw=1.05,color=GRID,zorder=1)
        c.plot([0,middle/60,6],[y]*3,ls="none",ms=5.6,marker=marker,color=color,
               mec="white",mew=.42,zorder=3)
        c.annotate(time_label,(middle/60,y),xytext=(5.6,0),textcoords="offset points",ha="left",
                   va="center",color=INK,weight=weight,fontsize=7.3,bbox=dict(fc="white",lw=0,pad=.4))
        for ax in d,e:
            # Symmetric display offsets in log cell count separate coincident
            # symbols at 100 cells. Numerical inputs are unchanged.
            x=ss.cells_per_visit.to_numpy()*2**([0.,0.,-.055,.055][i])
            if ax==d:
                val=100*ss.large_error_rate.to_numpy()
                low=100*ss.wilson_low.to_numpy()
                high=100*ss.wilson_high.to_numpy()
            else:
                val=ss.mse_deg2_h2.to_numpy()
                low=val-1.96*ss.mse_mcse.to_numpy()
                high=val+1.96*ss.mse_mcse.to_numpy()
            ax.errorbar(x,val,yerr=np.maximum(0,np.vstack((val-low,high-val))),color=color,
                        ls=style,lw=1.48 if i==3 else 1.18,marker=marker,ms=5.1,
                        capsize=2.3,capthick=.78,elinewidth=.8,mew=.5,mec="white",zorder=3+i)
        middle_row=ss[ss.cells_per_visit==50].iloc[0]
        value=100*middle_row.large_error_rate
        label=f"{value:.2f}%" if value>0 else "0%"
        d.annotate(label,(50,value),xytext=[(0,-8),(4,6),(8,6),(8,4)][i],
                   ha=["center","left","left","left"][i],va="center",textcoords="offset points",
                   color=color,fontsize=7.2,weight=weight)
    floor=pd.read_csv(DATA/"config-b-lower-bound-floor.csv")
    e.fill_between(floor.cells_per_visit,.075,floor.floor_mse_deg2_h2,color=MINT,lw=0,zorder=1)
    e.plot(floor.cells_per_visit,floor.floor_mse_deg2_h2,color=SLATE,lw=.85,ls=(0,(2,1.5)),zorder=2)
    e.text(47,.156,"Ziv–Zakai floor",ha="center",va="center",fontsize=7,color=INK)


def main():
    fig=canvas(150)
    draw_top(fig)
    draw_lower(fig)
    save(fig,4)


if __name__=="__main__":
    main()
