"""Figure 9. Trace experimental decisions from collection times to clock resolution.

All positions, curves and splits come from archived analyses. The four offset
diagrams are exact: each is the signed difference from a 24-hour clock at
the three selected liver harvests. Run from any directory with an output path.
"""
from style import *

BASE = ROOT / 'extended-analyses'
SCN = BASE / 'scn'
LIVER = BASE / 'liver'
HEIGHT = 153
RULES = [
    ('regular', 'Equal spacing', SLATE),
    ('normalized', 'Weighted window', ORANGE),
    ('PPS', 'PPS, four rivals', BLUE),
    ('band', 'PPS, full band', TEAL),
]
LIGHT = '#EDF2F5'


def label(f, x, y, s, size=7.4, color=INK, bold=False, ha='center', **kw):
    return f.text(x/180, 1-y/HEIGHT, s, fontsize=size, color=color, ha=ha,
                  va='center', weight='bold' if bold else 'normal', **kw)


def line(f, x0, y0, x1, y1, color=GRID, width=.58, **kw):
    f.add_artist(mpl.lines.Line2D([x0/180, x1/180], [1-y0/HEIGHT, 1-y1/HEIGHT],
                                 transform=f.transFigure, color=color, lw=width,
                                 solid_capstyle='butt', **kw))


def dot(f, x, y, color, size=4, marker='o', ec='white', **kw):
    f.add_artist(mpl.lines.Line2D([x/180], [1-y/HEIGHT], transform=f.transFigure,
                                 linewidth=0, linestyle='none', marker=marker, markersize=size,
                                 color=color, markeredgecolor=ec, markeredgewidth=.46, **kw))


def scn(f):
    """Common domain from reverse rotation through two or more turns per day."""
    curves = pd.read_csv(SCN / 'acceptance_curves.csv')
    table = pd.read_csv(SCN / 'whole_domain.csv').query(
        "n_each == 200 and regime == 'common_pps'").set_index('rule')
    panel(f, 1.4, 3.8, 'a', 'Compatible rates across SCN schedules')
    panel(f, 113.5, 3.8, 'b', 'Resolution by schedule')
    x0, w = 36.0, 74.0
    x = lambda r: x0 + w*(r + 7.5)/45
    label(f, 1.7, 10.1, 'Three harvests (CT)', 7.35, SLATE, ha='left')
    label(f, 1.7, 14.0, '200 neurons each', 7.35, SLATE, ha='left')
    label(f, 33.9, 12.1, '%', 7.1, SLATE, ha='right')
    for r, s in [(0,'Constant'), (12,'30 h'), (20,'18 h'), (30,'12 h')]:
        label(f, x(r), 13.1, s, 7.15, SLATE)
        dot(f, x(r), 15.8, ORANGE, 4, 'v', ORANGE)
    for r,s,c in [(15,'24 h', TEAL), (24,'15 h', PURPLE)]:
        label(f, x(r), 9.8, s, 7.7, c, True)
        line(f, x(r), 11.7, x(r), 17, c, .65)
    for xpos, s in [(121.0, 'Exclude\n4 rivals'), (139.4, 'Localize\n±4°/h'),
                    (155.5, 'Width\n(°/h)'), (171.3, 'Branches\n(no.)')]:
        label(f, xpos, 12.2, s, 7.15, SLATE, linespacing=1.12)

    for i,(rule,name,col) in enumerate(RULES):
        r = table.loc[rule]
        ct = list(map(int,r.schedule.split('-')))
        y = 17.6+14.1*i
        if i:
            line(f, 1.4, y-1.8, 178.5, y-1.8, GRID, .48)
        label(f, 1.7, y+1.6, name, 7.65, col, True, ha='left')
        # Shared CT scale, with the varied middle harvest highlighted.
        xx = [2.7 + (t-14)/40*22.8 for t in ct]
        line(f, xx[0], y+5.85, xx[-1], y+5.85, col, .8)
        for j,(value,xpos) in enumerate(zip(ct,xx)):
            dot(f, xpos, y+5.85, col if j==1 else 'white', 4.1 if j==1 else 3.4,
                ec=col)
        label(f, 1.7, y+9.55, 'CT '+', '.join(map(str,ct)), 7.1, INK, ha='left')

        a = axes(f, x0, y, w, 10.3)
        c = curves[curves.rule==rule].sort_values('rate')
        assert len(c) == 901
        a.axvspan(13.1,17.1,facecolor=MINT,lw=0)
        for rr in (0,12,20,30):
            a.axvline(rr, color='#D5C5BB', lw=.49, ls=(0,(2,2)))
        a.axvline(24,color=PURPLE,lw=.6, ls=(0,(2,1.25)))
        a.fill_between(c.rate, 0, c.acceptance*100, color=col, lw=0, alpha=.20)
        a.plot(c.rate,c.acceptance*100, color=col, lw=1.10,
               solid_capstyle='round', clip_on=False)
        value = 100*r.accepts_24_n/r.replays
        assert abs(value/100 - c.loc[c.rate==24, 'acceptance'].item()) < 1e-10
        a.plot(24, value, marker='o', ms=3.8, markerfacecolor='white',
               markeredgecolor=PURPLE, markeredgewidth=1.05,zorder=6,clip_on=False)
        a.text(25.95, np.clip(value,37,81), f'{value:.1f}%', color=PURPLE, weight='bold',
               ha='left',va='center',fontsize=7.05)
        a.set_xlim(-7.5,37.5)
        a.set_ylim(0,100)
        a.set_yticks([0,100])
        a.tick_params(length=0,labelsize=7,pad=2.7,labelcolor=SLATE)
        a.spines[['right','top','left']].set_visible(False)
        a.spines['bottom'].set_color('#C4D1D8')
        a.spines['bottom'].set_linewidth(.5)
        a.spines['bottom'].set_zorder(-1)
        a.set_xticks([])
        if i == 3:
            a.set_xticks([-7.5,0,5,10,15,20,24,30,37.5],
                         ['−7.5','0','5','10','15','20','24','30','37.5'])
            a.tick_params(axis='x',length=2, color=SLATE, width=.55)
            a.set_xlabel('Candidate rate (°/h)',fontsize=7.65,labelpad=1.7)
        # Same row order for the two outcomes, both requiring reference
        # retention as part of the event (denominator: all replays).
        for xc, field in [(121.0,'named_n'),(139.4,'localized_4_n')]:
            p = r[field]/r.replays
            best = r[field] == table.loc[[v[0] for v in RULES],field].max()
            label(f, xc, y+3.4, f'{100*p:.1f}%', 8.25, col if best else INK, best)
            line(f, xc-7, y+7.55, xc+7, y+7.55, LIGHT, 4.6)
            if p>0:
                line(f, xc-7, y+7.55, xc-7+14*p, y+7.55, col, 4.6)
        label(f, 155.5, y+5.25, f'{r.median_total_width:.2f}', 8.0, INK)
        label(f, 171.3, y+5.25, f'{int(r.median_branches)}', 8.0, INK)
    line(f, 1.4, 72.05, 27.1, 72.05)
    label(f, 1.7, 75.45, 'Replays accepting', 7.05, SLATE, ha='left')
    label(f, 1.7, 78.85, 'each rate (%)', 7.05, SLATE, ha='left')
    line(f, 113.5, 72.05, 178.5, 72.05)
    label(f, 113.7, 75.55, 'Both endpoints require reference retention.', 7.05, SLATE, ha='left')
    label(f, 113.7, 78.9, 'Width and branch count are medians.', 7.05, SLATE, ha='left')


def animal(f):
    """All 36 overlapping splits, paired across methods within each cell budget."""
    panel(f, 1.4, 86.6, 'c', 'A 24-h liver rhythm in held-out mice')
    folds = pd.read_csv(LIVER / 'liver-folds.csv.gz').query(
        "tolerance == 'pilot_four_time'")
    summary = pd.read_csv(LIVER / 'liver-summary.csv').query(
        "tolerance == 'pilot_four_time'")
    label(f,1.7,92.35, 'Retain 24 h and exclude a constant signal and a 12-h rhythm', 7.7, SLATE, ha='left')
    names = ['Equal spacing','PPS','Normalized window']
    for idx,n in enumerate([50,100,200]):
        sub = folds[folds.n_cells==n].pivot(index='fold', columns='rule',
                                          values='joint_exclude_distant')
        yy = sub[names].to_numpy()*100.
        assert yy.shape==(36,3)
        if n in (50,100):
            assert np.all(yy[:,1]>yy[:,0])
        avg = yy.mean(axis=0)
        agg = summary[summary.n_cells==n].set_index('rule').loc[names,'joint_exclude_distant']
        np.testing.assert_allclose(avg,100*agg,rtol=1e-9)
        x0, w = 13.75+32.5*idx, 29.75
        a = axes(f, x0, 102.9, w, 33.4)
        a.set_xlim(-.37,2.37)
        a.set_ylim(0,100)
        a.set_yticks(np.arange(0,101,25))
        a.set_xticks([])
        a.tick_params(axis='y',length=0, pad=2,labelsize=7,labelcolor=SLATE,labelleft=idx==0)
        if idx==0:
            a.set_ylabel('Joint success (%)',labelpad=.85,fontsize=7.5)
        a.spines[:].set_visible(False)
        a.grid(True,axis='y',color=GRID,lw=.5)
        a.set_axisbelow(True)
        label(f, x0+w/2, 98, f'{n} cells per visit', 7.8, INK, True)
        a.plot([0,1,2],yy.T,color=SLATE,linewidth=.54,alpha=.36,zorder=2,clip_on=False)
        a.plot([0,1,2],avg, color=INK, lw=1.25,zorder=4)
        for k,(key,c) in enumerate(zip(['Equal','PPS','Window'],[SLATE,TEAL,ORANGE])):
            a.scatter([k]*36,yy[:,k],s=4.3,c=c,lw=0,alpha=.6,zorder=3,clip_on=False)
            a.plot([k], [avg[k]],marker='o',ms=5.9,mfc=c,mec='white',mew=.7,
                   zorder=5,clip_on=False)
            x = x0 + (k+.37)/2.74*w
            label(f,x,139.9,key,7.0,c,k==1)
            label(f,x,144.0,f'{avg[k]:.1f}',7.85,c,True)
    label(f,12,144.0,'Mean',7.0,SLATE,ha='right')
    line(f, 1.9, 149.3, 8.3, 149.3, SLATE, .6)
    label(f, 9.4, 149.3, 'Each split', 7.3, SLATE, ha='left')
    line(f, 23.9, 149.3, 30.3, 149.3, INK, 1.35)
    dot(f,27.1,149.3,TEAL,4.9)
    label(f,31.7,149.3,'Mean',7.3,INK,ha='left')
    label(f, 43.2, 149.3, 'PPS exceeds equal spacing in 36/36 splits at 100 cells',
          7.15, TEAL, True, ha='left')


def phase(f):
    """Contrasts and their exact angular family-overlap thresholds."""
    panel(f, 113.5, 86.6, 'd', 'Phase offsets from 24 h')
    t = pd.read_csv(LIVER / 'liver-schedules.csv.gz')
    selected = t[t.PPS_selected].sort_values('fold')
    assert selected.schedule.eq('0-12-18').all() and len(selected)==36
    tol = selected.pilot_tolerance_deg.to_numpy()
    times = np.array(list(map(float,selected.schedule.iat[0].split('-'))))
    label(f, 113.7, 92.35, 'PPS harvests at ZT0, 12 and 18', 7.7, SLATE, ha='left')
    x0, w = 120.0, 57.8
    a = axes(f, x0, 117.0, w, 26.9)
    a.set(xlim=(-.5,4.5),ylim=(0,54))
    a.spines[:].set_visible(False)
    a.axhspan(tol.min(), tol.max(), color=MINT, lw=0)
    a.axhline(np.median(tol),color=TEAL,ls=(0,(2,1.8)),lw=.7)
    a.set_xticks([])
    a.set_yticks([0,15,30,45],['0°','15°','30°','45°'])
    a.tick_params(axis='y', length=0,pad=2,labelsize=7,labelcolor=SLATE)
    a.grid(axis='y',color='#CCDBE0',lw=.5)
    a.set_axisbelow(True)
    a.axhline(0,color='#C1D0D6',lw=.6,clip_on=False)
    for i,(r,s) in enumerate([(12,'30 h'),(20,'18 h'),(30,'12 h'),(0,'Constant')]):
        x = x0+(i+.5)*w/5
        q = np.mod((r-15.)*times,360)
        # Find the smallest arc containing all three relative clock phases.
        ordered = np.sort(q)
        gaps = np.diff(np.r_[ordered,ordered[0]+360])
        start = ordered[(np.argmax(gaps)+1)%len(ordered)]
        extent = 360-gaps.max()
        limit = extent/4
        col = TEAL if limit > np.median(tol) else BLUE
        g = axes(f, x-5.0, 97.1, 10., 10.)
        g.set(xlim=(-1.25,1.25), ylim=(-1.25,1.25))
        g.set_axis_off()
        g.add_patch(mpl.patches.Circle((0,0),1,fill=False,edgecolor='#C9D5DC',lw=.85))
        g.add_patch(mpl.patches.Wedge((0,0),1,90-start-extent,90-start,
                                      facecolor=col,edgecolor='none',alpha=.2))
        u = np.deg2rad(np.linspace(start,start+extent,180))
        g.plot(np.sin(u),np.cos(u),color=col,lw=1.55)
        qq = np.deg2rad(q)
        g.scatter(np.sin(qq),np.cos(qq),s=9,facecolor=col,edgecolor='white',lw=.35,zorder=5)
        label(f,x,109.5,s,7.25,col,True)
        a.plot([i,i],[0,limit],color=col,lw=1.7,solid_capstyle='butt')
        a.plot([i],[limit],marker='D',mfc=col,mec='white',mew=.58,ms=4.6)
        a.text(i,limit+5.7, f'{limit:g}°',ha='center',va='center',color=col,
               fontsize=7.15,weight='bold')
    # Displace along x only, deterministically, to keep equal or nearby angles distinct.
    xx, yy = [], []
    for theta in np.sort(tol):
        offset = next(d for d in [0,.105,-.105,.21,-.21,.315,-.315,.42,-.42]
                      if all(abs(d-x)>.101 or abs(theta-y)>1.91
                             for x,y in zip(xx,yy)))
        xx.append(offset)
        yy.append(theta)
    a.scatter(4+np.array(xx),yy,s=8.6,facecolor='white',edgecolor=TEAL,lw=.65,zorder=5)
    label(f,x0+4.5*w/5,109.5,'Fitted',7.2,INK,True)
    label(f,113.7,114.1,'Overlap limit and fitted allowance',7.35,SLATE,ha='left')
    label(f,113.7,149.3,f'Median allowance across splits   {np.median(tol):.1f}°',
          7.35,TEAL,True,ha='left')


def main():
    fig = canvas(HEIGHT)
    scn(fig)
    line(fig, 1.4, 82.1, 178.6, 82.1, '#BFD0D8', .66)
    animal(fig)
    phase(fig)
    save(fig,9)


if __name__ == '__main__':
    main()
