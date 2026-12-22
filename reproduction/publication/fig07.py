"""Figure 7. Sampling palbociclib-treated RPE1 cells at informative ages."""
import sys
from style import *
from matplotlib.patches import Ellipse, Rectangle
from matplotlib.lines import Line2D

sys.path.insert(0, str(ROOT / 'rpe1-biology'))
from common import ARCHIVES, _read_archive, complex_matrix, per_cell_information

H = 157
BIO = ROOT / 'rpe1-biology' / 'results'
ROB = ROOT / 'drug-robustness' / 'results'
ARC = 'angle (studentized bootstrap)'
PPS = 'PPS, treated weights'
DESIGNS = [
    (PPS, 'PPS, treated weights', TEAL),
    ('PPS, untreated weights', 'PPS, untreated weights', BLUE),
    ('Unweighted window', 'Unweighted window', PURPLE),
    ('Unweighted window, tied twin', 'Unweighted, tied', PURPLE),
    ('Unweighted window, mirrored', 'Unweighted, mirrored', PURPLE),
    ('Quarter turn, early', 'Early quarter turn', ORANGE),
    ('Quarter turn, late', 'Late quarter turn', ORANGE),
    ('Shifted', 'Shifted', SLATE),
    ('Equal', 'Equal spacing', SLATE)
]


def label(fig, x, y, s, size=7.5, color=INK, bold=False, ha='left'):
    fig.text(x/180, 1-y/H, s, ha=ha, va='center', color=color,
             fontsize=size, weight='bold' if bold else 'normal')


def biology(fig):
    panel(fig, 2, 3.5, 'a', 'The FUCCI axis is most informative 30–90 min after division under palbociclib')
    info = pd.read_csv(BIO / 'information-profiles.csv')
    ax = axes(fig, 15, 9.5, 67, 26.5)
    ax.axvspan(30, 90, fc=MINT, lw=0)
    for name, color in [('0303 control', BLUE), ('drug', ORANGE)]:
        table = info[info.group == name]
        ax.plot(table.frame * 5, table.per_cell_information, color=color, lw=1.35)
    ax.set_yscale('log')
    ax.set_ylim(4e-4, 100)
    ax.set_yticks([.001,.1,10])
    ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xlim(30, 390)
    ax.set_xticks([30,90,150,210,270,330,390])
    ax.set_xlabel('Minutes after division')
    ax.set_ylabel('Information per cell')
    ax.grid(axis='y')
    ax.text(360, 2.3, 'Untreated', color=BLUE, ha='right', size=7.7)
    ax.text(137, .004, 'Palbociclib', color=ORANGE, size=7.7)
    ax.plot([30,80,90], table.set_index('frame').loc[[6,16,18], 'per_cell_information'],
            'o', ms=4.2, mfc=TEAL, mew=.55, mec='white', zorder=8, clip_on=False)
    label(fig, 135, 10.4, 'FUCCI covariance in 73 treated cells', 8.4, INK, True, 'center')
    label(fig, 113, 16, 'PPS harvests', 7.8, TEAL, True, 'center')
    label(fig, 157.5, 16, 'Later regular visits', 7.8, SLATE, True, 'center')
    z = complex_matrix(_read_archive(ARCHIVES['drug'], 'drug').values(), 79)
    assert len(z) == 73
    assert np.allclose(per_cell_information(z)[6:], table.per_cell_information)
    for x, minute in zip([96,113,130,149,166], [30,80,90,210,390]):
        v = z[:, minute//5]
        cov = np.cov(v.real, v.imag)
        values, vectors = np.linalg.eigh(cov)
        ang = np.degrees(np.arctan2(*vectors[::-1,1]))
        rho = np.diff(values)[0] / values.sum()
        assert np.isclose(rho, table.set_index('frame').loc[minute//5, 'gap'])
        label(fig, x, 20.5, f'{minute} min', 7.6, INK, False, 'center')
        a = axes(fig, x-7.4, 23, 14.8, 14.8)
        a.set(xlim=(-.13,.13), ylim=(-.13,.13))
        a.axis('off')
        a.axhline(0, color=GRID, lw=.6)
        a.axvline(0, color=GRID, lw=.6)
        a.add_patch(Ellipse((0,0), *(2*np.sqrt(values[::-1])), angle=ang,
                           ec=ORANGE, fc=mpl.colors.to_rgba(ORANGE,.2), lw=1.1))
        label(fig, x, 40.3, f'ρ = {rho:.2f}', 7.6, ORANGE, True, 'center')
    label(fig, 135, 44.8, 'Geminin (x) and Cdt1 (y) on a common scale', 7.4, SLATE, False, 'center')


def timing(fig, plr):
    panel(fig, 2, 51, 'b', 'Visit timing and joint success at 24 treated cells per visit')
    panel(fig, 119, 51, 'c', 'Joint success by budget (%)')
    pc = pd.read_csv(ROB / 'power-curves.csv')
    tw = pd.read_csv(ROB / 'window-twins.csv')
    label(fig, 2, 57.7, 'Sampling rule', 7.8, INK, True)
    label(fig, 54, 57.7, 'Minutes after division', 7.8, INK, True, 'center')
    label(fig, 89, 57.7, 'Profile set', 7.8, INK, True, 'center')
    label(fig, 107, 57.7, 'Arcs', 7.8, INK, True, 'center')
    label(fig, 149, 57.7, 'Treated cells per visit', 7.8, INK, True, 'center')
    nrow = len(DESIGNS)
    row_h = 4.6
    y0 = 64
    visits = axes(fig, 33.5, y0, 43, row_h*nrow)
    visits.set(xlim=(20,400), ylim=(nrow-.5,-.5))
    visits.set_xticks([30,120,210,300,390])
    visits.xaxis.tick_top()
    visits.tick_params(axis='x', length=0)
    visits.set_yticks([])
    visits.grid(axis='x', color=GRID, lw=.55)
    visits.spines[:].set_visible(False)
    cells = sorted(plr.n.unique())
    heat = axes(fig, 119.5, y0, 58, row_h*nrow)
    heat.set(xlim=(-.5,len(cells)-.5), ylim=(nrow-.5,-.5))
    heat.set_xticks(np.arange(len(cells)), cells)
    heat.set_yticks([])
    heat.xaxis.tick_top()
    heat.tick_params(length=0)
    heat.spines[:].set_visible(False)
    grad = mpl.colors.LinearSegmentedColormap.from_list(
        'success', ['#F1F5F7','#BCE2DB','#70BEB2',TEAL,'#00584F'])
    for i,(name, text, color) in enumerate(DESIGNS):
        pos = y0+(i+.5)*row_h
        s = plr[plr.design == name].set_index('n')
        tab = tw if name.startswith('Unweighted') else pc
        arc = tab[(tab.design == name) & (tab.n == 24) & (tab.arc_method == ARC)].iloc[0]
        assert arc.frames == s.loc[24,'frames']
        mins = np.array(list(map(int,arc.frames.split()))) * 5 + 30
        if i == 0:
            assert list(mins) == [30,80,90]
            fig.add_artist(Rectangle((1/180, 1-(y0+row_h)/H), 115/180, row_h/H,
                                     fc=MINT, ec='none', zorder=-1, transform=fig.transFigure))
            visits.patch.set_alpha(0)
        label(fig, 2, pos, text, 7.4, color if i < 2 else INK, i==0)
        visits.plot([30,390],[i,i],color=GRID,lw=.75)
        visits.plot([mins.min(),mins.max()],[i,i],color=color,lw=1.1)
        visits.plot(mins,[i]*3,'|',color=color,ms=7.7,mew=1.7)
        label(fig,89,pos, f"{s.loc[24,'both_excluded']*100:.2f}%", 7.7,
              TEAL if not i else INK, not i, 'center')
        label(fig,107,pos, f'{arc.both_excluded*100:.2f}%', 7.7, SLATE, False, 'center')
        for j,n in enumerate(cells):
            p = s.loc[n,'both_excluded']
            heat.add_patch(Rectangle((j-.5,i-.5),1,1,fc=grad(p),ec='white',lw=.6))
            heat.text(j, i, f'{100*p:.2f}',
                      color='white' if p >= .61 else INK, ha='center',va='center',
                      fontsize=7.3, weight='bold' if not i else 'normal')


def cohorts(fig):
    panel(fig, 2, 111, 'd', 'Gain from treatment-specific PPS after replanning')
    data = pd.read_csv(ROB / 'cohort-bootstrap-plr.csv')
    ax = axes(fig, 35, 121, 43, 25)
    ax.set(xlim=(-6,77),ylim=(2.5,-.5))
    ax.set_xticks([0,20,40,60])
    ax.grid(axis='x')
    ax.axvline(0, lw=.7, color=INK, dashes=(2,1.5))
    ax.set_xlabel('Gain (percentage points)')
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    label(fig,2,117,'Comparator',7.5,INK,True)
    label(fig,82.8,117,'Median',7.5,INK,True,'center')
    label(fig,96,117,'Positive',7.5,INK,True,'center')
    for i,(key, title, color) in enumerate([('unweighted_window','Unweighted window',PURPLE),
                                           ('pps_untreated_weights','PPS, untreated weights',BLUE),
                                           ('quarter_turn_early','Early quarter turn',ORANGE)]):
        for j,n in enumerate((16,24)):
            z = data[data.n==n]
            d = 100*(z.pps_treated_weights_both-z[key+'_both'])
            assert len(d) == 200
            lo,q1,med,q3,hi = np.percentile(d,[2.5,25,50,75,97.5])
            y = i+(j-.5)*.43
            pos = 121+(y+.5)*25/3
            if j == 0:
                label(fig,2,pos+1.7,title,7.3,INK)
            ax.plot([lo,hi],[y,y],color=color,lw=.85)
            ax.plot([q1,q3],[y,y],color=color,lw=3.4,solid_capstyle='round')
            ax.plot(med,y,marker='o' if j else 's',color=color,ms=3.8,mec=color,mfc='white',mew=1)
            label(fig,82.8,pos,f'+{med:.2f}',7.3,color,j==1,'center')
            label(fig,96,pos,f'{100*(d>0).mean():.1f}%',7.3,color,j==1,'center')
    ax.legend(handles=[Line2D([],[],color=INK,ls='',marker=m,mfc='white',ms=3.7,
                               label=f'{n} cells') for m,n in [('s',16),('o',24)]],
              ncol=2,loc='center',bbox_to_anchor=(.5,1.16),fontsize=7.4,
              columnspacing=1,handletextpad=.3,handlelength=.8)


def retention(fig,plr):
    panel(fig,105,111,'e','Reference retention at PPS visits')
    ax = axes(fig,118.5,118,58,28)
    arcs = pd.read_csv(ROB/'arc-validity.csv')
    a = arcs[arcs.cohort.str.startswith('treated') & (arcs.design == PPS)]
    series = [
        (None, 'Profile set', TEAL, 'o', '-'),
        (ARC, 'Bootstrap arcs', BLUE, '^', (0,(3,1.5))),
        ('moment ellipse (Wald)','Wald ellipse', SLATE,'s',(0,(1.5,1.2))),
        ('direction only (spatial sign)','Spatial sign', PURPLE,'D','-'),
        ('angle (delta method)','Delta method', ORANGE,'v','-')]
    ax.axhline(95,lw=.7,color=SLATE,ls='--')
    for method,label_,color,marker,ls in series:
        s = (plr[plr.design == PPS] if method is None else a[a.arc_method == method]).sort_values('n')
        ax.plot(s.n,s.kept*100,lw=1.3 if method is None else 1.1,color=color,ms=4,
                marker=marker,mec='white',mew=.42,ls=ls,label=label_)
    ax.set(xlim=(5.4,24.6), ylim=(72,102))
    ax.set_xticks([6,8,12,16,20,24])
    ax.set_yticks([75,80,85,90,95,100])
    ax.grid(axis='y')
    ax.set_xlabel('Treated cells per visit')
    ax.set_ylabel('Retained (%)')
    ax.legend(loc='lower right',fontsize=7.2,handlelength=1.5,labelspacing=.22,
              borderaxespad=.1,handletextpad=.35,frameon=True,edgecolor='none',framealpha=1)


def main():
    fig = canvas(H)
    plr = pd.read_csv(ROB/'plr-bootstrap.csv')
    biology(fig)
    timing(fig,plr)
    cohorts(fig)
    retention(fig,plr)
    save(fig,7)


if __name__ == '__main__':
    main()
