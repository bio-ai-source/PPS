"""Figure 3. Gaussian calibration and the geometric origin of the budget gap.

Run python fig03.py OUTPUT_DIRECTORY. The two sets of axis diagrams are
computed from the same Gaussian model as the archived KL values, and checked
against them. No random samples or fitted trend lines are used for the axes.
"""
from style import *
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Wedge

DATA = ROOT / "achievability" / "results"
# Label, colour, marker, line pattern, column in gap-decomposition.csv.
STYLE = {
    "cap": ("TV bound", SLATE, None, "-", "cap"),
    "np": ("Known phase", INK, ".", (0, (1, 1.5)), "neyman_pearson"),
    "maximin": ("Phase invariant", BLUE, "D", (0, (4, 1.6)), "maximin"),
    "plr": ("Profile likelihood", TEAL, "o", "-", "plr_joint"),
    "gated": ("Interval projection", ORANGE, "^", (0, (4.8, 1.4, 1.2, 1.4)), "gated_joint"),
}


def mark(key, s=4.7):
    _, c, m, _, _ = STYLE[key]
    return dict(color=c, marker=m, ms=s if key != "np" else .95*s,
                mfc="white" if key == "maximin" else c,
                mec=c if key in ("maximin","np") else "white",
                mew=.84 if key == "maximin" else .36)


def curves(fig, rows, counts):
    a = axes(fig, 14, 10, 70.5, 42)
    b = axes(fig, 104.5, 10, 71, 42)
    panel(fig, 2, 3.5, "a", "Separation across 88 three-visit schedules")
    panel(fig, 92.5, 3.5, "b", "Exclusion at visits (0, 0.29, 0.73)")
    for ax in a, b:
        ax.set(xscale="log", ylim=(-3,104), yticks=[0,20,40,60,80,100])
        ax.minorticks_off()
        for y in [20,40,60,100]:
            ax.axhline(y,color=GRID,lw=.48,zorder=0)
        ax.axhline(80,color=SLATE,lw=.8,ls=(0,(3,2)),zorder=1)

    # Compute the TV ceiling from the analytical bound in Theorem 2.
    kl = np.geomspace(4e-3,4e2,600)
    cap = 100*np.minimum(1,.05+np.sqrt(-np.expm1(-kl/2)))
    a.fill_between(kl,cap,104,color="#EDF2F5",lw=0,zorder=.5)
    a.plot(kl,cap,color=SLATE,lw=1.25,zorder=2)
    a.text(.007,90,"TV bound",color=SLATE,weight="bold",fontsize=7.5)
    a.text(.007,69,"80% target",color=SLATE,fontsize=7.5)
    for key,ms,z in [("gated",4.1,3),("maximin",4.4,4),("plr",3.8,5),("np",3.8,6)]:
        a.plot(rows.KL, 100*rows[STYLE[key][4]], ls="none", zorder=z, **mark(key,ms))
    a.set(xlim=(4e-3,4e2),xlabel="Closest-law KL divergence (nats)", ylabel="Endpoint attained (%)")
    a.set_xticks([.01,.1,1,10,100],["0.01","0.1","1","10","100"])
    cross = pd.read_csv(DATA/"kl-for-80.csv").query("target_power == 0.8").set_index("procedure")
    a.text(26,58,"80% joint\nsuccess",ha="left",va="center",fontsize=7.5,linespacing=1.02,bbox=dict(fc="white",lw=0,pad=.3))
    for yy,k in [(43,"plr"),(31,"gated")]:
        v=cross.loc[STYLE[k][-1],"KL_needed"]
        a.plot(24,yy,ls="none",**mark(k))
        a.annotate(f"{v:.2f} nats",(24,yy),xytext=(4.7,0),textcoords="offset points",
                   va="center",ha="left",color=STYLE[k][1],fontsize=7.5,weight="bold",bbox=dict(fc="white",lw=0,pad=.2))

    data=pd.read_csv(DATA/"cell-count-curves.csv")
    data=data[data.schedule=="Nonuniform"]
    for key,(_,color,_,ls,_) in STYLE.items():
        sub=data[data.procedure==key].sort_values("cells_per_visit")
        x=sub.cells_per_visit
        if sub.exclusion_low.notna().any():
            b.fill_between(x,100*sub.exclusion_low,100*sub.exclusion_high,facecolor=color,
                           alpha=.23,edgecolor="none",zorder=1.5)
        b.plot(x,100*sub.exclusion,color=color,lw=1.45 if key=="plr" else 1.15,ls=ls,zorder=2)
        n=counts.loc[key,"Nonuniform"]
        if key=="cap":
            b.plot(n,80,ls="none",marker="|",ms=6,color=color,mew=1.2,zorder=4)
        else:
            b.plot(n,80,ls="none",zorder=5 if key=="np" else 4,**mark(key))
        if key in ("plr","gated"):
            b.vlines(n,0,80,color=color,lw=.65,ls=(0,(2.8,2.2)),zorder=1)
            b.annotate(f"{n:,} cells",(n,24 if key=="plr" else 49),xytext=(-4,0) if key=="plr" else (4,0),
                       textcoords="offset points",va="center",ha="right" if key=="plr" else "left",
                       color=color,weight="bold",fontsize=7.6)
    b.set(xlim=(55,8500),xlabel="Cells per visit", ylabel="Rival excluded (%)")
    b.set_xticks([100,300,1000,3000,8000],["100","300","1,000","3,000","8,000"])
    b.text(7200,83.5,"80% target",color=SLATE,ha="right",fontsize=7.5)
    handles = [Line2D([],[],ls=v[3],lw=1.25,label=v[0],**mark(k)) for k,v in STYLE.items()]
    fig.legend(handles=handles,ncol=5,loc="center",bbox_to_anchor=(.5,1-66/HEIGHT),
               handlelength=2.15,handletextpad=.5,columnspacing=1.6,
               fontsize=7.6,frameon=False,borderaxespad=0)


def profiled_axes(row):
    """Major axes at the true phase and the minimizing rival phase, in radians."""
    t=row[["time_1","time_2","time_3"]].to_numpy(float)
    # Same parameters and time convention as achievability/common.py.
    r=.2*np.exp(-2*t)
    q=4*8000*r**2/(1-r**2)
    phi=.23
    phi_rival=phi+.5*np.angle(q@np.exp(2j*np.pi*t))
    truth=phi+.75*np.pi*t
    rival=phi_rival-.25*np.pi*t
    assert np.isclose(.5*q@(np.sin(truth-rival)**2),row.KL,rtol=1e-10)
    return t,truth,rival


def discs(fig, rows):
    # Equal physical dimensions on the two axes keep every angle undistorted.
    ax=axes(fig,2,79,64,49)
    ax.set(xlim=(0,64),ylim=(0,49))
    ax.set_axis_off()
    for x,c,ls,label in [(1,INK,"-","True rate"),(33,ORANGE,(0,(2,1)),"Rival rate")]:
        ax.plot([x,x+7],[46.8]*2,color=c,lw=1.5,ls=ls)
        ax.text(x+9,46.8,label,va="center",ha="left",color=c,fontsize=7.6)
    for name,y,marker,col,face in [("Nonuniform",34.2,"o",TEAL,TEAL),("Near alias",13,"s",ORANGE,"white")]:
        t,true,rival=profiled_axes(rows[rows.schedule==name].iloc[0])
        ax.plot(2,y+1.9,ls="none",marker=marker,ms=4.8,mfc=face,mec=col,mew=1)
        ax.text(5,y+1.9,name,ha="left",va="center",weight="bold",fontsize=7.5,color=col)
        ax.text(5,y-2.4,"Axis gap",ha="left",va="center",fontsize=7.3,color=SLATE)
        for x,tm,u,v in zip([28,42.7,57.4],t,true,rival):
            gap=(np.degrees(u-v)+90)%180-90
            ax.add_patch(Circle((x,y),5.2,facecolor="#F4F7F9",ec="#BACBD2",lw=.55))
            for flip in [0,180]:
                a=np.degrees(v)+flip
                ax.add_patch(Wedge((x,y),5.1,min(a,a+gap),max(a,a+gap),color="#F4D49D",lw=0))
            for theta,color,width,style in [(u,INK,1.65,"-"),(v,ORANGE,1.32,(0,(2.1,1.35)))]:
                d=np.array([-4.9,4.9])
                ax.plot(x+np.cos(theta)*d,y+np.sin(theta)*d,color=color,lw=width,ls=style)
            ax.text(x,y+7.6,f"t = {tm:g}",ha="center",va="center",fontsize=7.1,color=INK)
            ax.text(x,y-7.6,f"{abs(gap):.2f}°",ha="center",va="center",fontsize=7.3,color=INK)
    ax.plot([0,64],[23.6]*2,lw=.55,color=GRID)


def counts_panel(fig, counts):
    ax=axes(fig,104.5,81,72.5,35.5)
    ax.set(xscale="log",xlim=(8,3e8),ylim=(-.55,4.55),yticks=[])
    ax.set_xticks([1e2,1e3,1e4,1e5,1e6,1e7],["10²","10³","10⁴","10⁵","10⁶","10⁷"])
    ax.set_xlabel("Cells per visit for 80% exclusion")
    ax.minorticks_off()
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x",color=GRID,lw=.5,zorder=0)
    for y,k in enumerate(reversed(STYLE)):
        fmt={"weight":"bold" if k=="plr" else "normal","fontsize":7.5}
        if k=="plr":
            ax.axhspan(y-.46,y+.46,facecolor=MINT,edgecolor="none",zorder=.6)
        ax.text(6.6,y,STYLE[k][0],ha="right",va="center",color=TEAL if k=="plr" else INK,**fmt)
        n,m=counts.loc[k,["Nonuniform","Near alias"]]
        ax.plot([n,m],[y,y],color=TEAL if k=="plr" else "#B9C9D2",lw=1.55,zorder=2)
        ax.plot(n,y,marker="o",color=TEAL,ls="none",ms=5,mew=.4,mec="white")
        ax.plot(m,y,marker="s",mfc="white",mec=ORANGE,mew=1,ls="none",ms=4.5)
        ax.annotate(f"{n:,}",(n,y),xytext=(-4.5,0),textcoords="offset points",ha="right",va="center",color=TEAL,**fmt)
        ax.annotate(f"{m:,}",(m,y),xytext=(4.6,0),textcoords="offset points",ha="left",va="center",color=INK,**fmt)
        ax.text(np.sqrt(n*m),y,f"{m/n:,.0f}×",ha="center",va="center",
                bbox=dict(facecolor=MINT if k=="plr" else "white",lw=0,pad=1.5),
                color=TEAL if k=="plr" else SLATE,**fmt)


HEIGHT=129
def main():
    fig=canvas(HEIGHT)
    rows=pd.read_csv(DATA/"gap-decomposition.csv")
    counts=pd.read_csv(DATA/"cell-counts.csv").query("target_power == 0.8 and event == 'exclusion'")
    counts=counts.pivot(index="procedure",columns="schedule",values="cells_per_visit")
    curves(fig,rows,counts)
    panel(fig,2,74.3,"c","Separating the rival axes reduces the required cell count")
    discs(fig,rows)
    counts_panel(fig,counts)
    save(fig,3)


if __name__=="__main__":
    main()
