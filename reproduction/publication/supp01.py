"""Supplementary Figure 1. FUCCI axes and the PCNA-defined S phase in U2OS."""
from style import *
from matplotlib.patches import Circle

DATA = ROOT/'external-check'/'results'
DARK = '#414D55'
GREEN = '#138054'
H = 62


def label(fig,x,y,s,c=INK,size=7.5,ha='left',bold=False):
    fig.text(x/180,1-y/H,s,color=c,ha=ha,va='center',fontsize=size,
             weight='bold' if bold else 'normal')


def chart(fig,x):
    ax=axes(fig,x,22,69,29)
    ax.grid(axis='y')
    ax.set(xlim=(-.32,6.32),ylim=(25,102),xticks=range(7),yticks=[30,45,60,75,90],
           xlabel='Time after telophase (h)',ylabel='Axis angle (°)')
    return ax


def fitted(ax,t,v,c,name,expected=None):
    slope,intercept=np.polyfit(t,v,1)
    fit=slope*t+intercept
    if expected is not None:
        np.testing.assert_allclose(fit,expected,atol=1e-9,rtol=0)
    rate=f'{slope:.2f}'.replace('-','−')
    ax.plot(t,v,color=c,lw=1.45,label=f'{name}   {rate}°/h',zorder=4)
    ax.plot(t,fit,color=c,lw=1,ls=(0,(3.5,2)),zorder=3)
    return slope


def main():
    dense=pd.read_csv(DATA/'dense.csv').query('start_min==0')
    phase=pd.read_csv(DATA/'phase-decomposition.csv').query('start_min==0')
    fig=canvas(H)
    panel(fig,2,3.5,'a','Axis rotation in disjoint U2OS subsets')
    a=chart(fig,15)
    b=chart(fig,106)
    for group,n,color,y in [('A',12,BLUE,10.5),('B',13,ORANGE,16.8)]:
        tab=dense[dense.cohort==group]
        t=tab.minutes_from_telophase/60
        fitted(a,t,tab.unwrapped_axis_deg,color,f'{group} ({n} cells)',tab.fitted_axis_deg)
        label(fig,12.2,y,group,color,8,ha='right',bold=True)
        for h in range(7):
            angle=tab.loc[tab.minutes_from_telophase==h*60,'unwrapped_axis_deg'].item()
            xpos=15+69*(h+.32)/6.64
            glyph=axes(fig,xpos-2.9,y-2.9,5.8,5.8)
            glyph.set(xlim=(-1.1,1.1),ylim=(-1.1,1.1))
            glyph.axis('off')
            glyph.add_patch(Circle((0,0),1,fc=mpl.colors.to_rgba(color,.08),ec=GRID,lw=.55))
            v=.84*np.exp(1j*np.deg2rad(angle))
            glyph.plot([-v.real,v.real],[-v.imag,v.imag],color=color,lw=1.45,solid_capstyle='round')
    label(fig,84,3.5,'Hourly axes',SLATE,7.5,ha='right')

    t=phase.minutes_from_telophase/60
    total=phase.total_axis_deg
    within=phase.within_phase_axis_deg
    before=fitted(b,t,total,DARK,'Total covariance')
    after=fitted(b,t,within,GREEN,'Within PCNA phases')
    np.testing.assert_allclose([before,after],[phase.total_rate_deg_h.iloc[0],
                                phase.within_phase_rate_deg_h.iloc[0]],rtol=0,atol=1e-9)
    b.fill_between(t,total,within,color=GREEN,alpha=.13,lw=0,zorder=2)
    panel(fig,93,3.5,'b',f'Phase centring retains {100*after/before:.1f}% of the slope')
    np.testing.assert_array_equal(phase.phase2_cells,dense[dense.cohort=='all'].s_phase_cells)
    label(fig,104,11.6,'S phase',GREEN,7.5,ha='right',bold=True)
    label(fig,104,17.7,'of 25',SLATE,7.5,ha='right')
    for h in range(7):
        count=phase.loc[phase.minutes_from_telophase==h*60,'phase2_cells'].item()
        x=106+69*(h+.32)/6.64
        m=axes(fig,x-3.6,7.6,7.2,7.2)
        m.set(xlim=(-.58,4.58),ylim=(-.58,4.58))
        m.axis('off')
        k=np.arange(25)
        m.scatter(k%5,k//5,c=np.where(k<count,GREEN,'#D8E2E5'),s=9,linewidths=0)
        label(fig,x,17.7,str(count),GREEN,7.7,ha='center',bold=True)
    for ax in (a,b):
        ax.legend(loc='lower left',frameon=True,edgecolor='none',framealpha=1,fontsize=7.5,handlelength=1.4,labelspacing=.35,handletextpad=.5)
    save(fig,1)


if __name__ == '__main__':
    main()
