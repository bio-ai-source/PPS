"""Supplementary Figure 3. Observed success of every three-harvest SCN design."""
from style import *

# The symbols and colours are the same as in the supplementary caption.
COMBINED, BAND, REGULAR, OTHER = '#1565A8', '#1B9474', '#D15329', '#C6CFD8'
DESIGNS = [('PPS forecast', 'o', COMBINED, 6.4),
           ('Band PPS', 'D', BAND, 5.15),
           ('Equal intervals', 's', REGULAR, 4.25),
           ('Unequal intervals', 'o', OTHER, 3.55)]
TIMES = np.arange(14, 59, 4)


def timelines(fig, x, y, selected):
    """Each mini-timeline uses the same CT14 to CT58 grid of 12 harvests."""
    fig.add_artist(mpl.patches.Rectangle(((x-.4)/180,1-(y+5.0*len(selected)+2.05)/76),
                   44.0/180,(5.0*len(selected)+4.1)/76,transform=fig.transFigure,
                   facecolor='white',linewidth=0,zorder=.1))
    fig.text((x+21.1)/180, 1-y/76, 'Harvest times (CT)', fontsize=7.4, color=INK,
             fontweight='bold', ha='center', va='center')
    for j,(r,kind) in enumerate(selected):
        _, marker, color, _ = DESIGNS[kind]
        ct = np.array(list(map(int, r.schedule.split('-'))))
        assert np.isin(ct, TIMES).all()
        row = y+5.0*(j+1)
        a = axes(fig, x, row-2.3, 23.5, 4.6)
        a.set_zorder(.2)
        a.set(xlim=(12,60), ylim=(-1,1))
        a.set_axis_off()
        a.plot(TIMES, np.zeros(12), c=GRID, lw=.68, marker='o', ms=1.75, mec='none')
        a.plot(ct, np.zeros(3), marker=marker, lw=1.03, c=color, ms=4.35 if kind==0 else 3.8,
               mew=.5, mec='white')
        fig.text((x+25.0)/180, 1-row/76, ', '.join(map(str,ct)), fontsize=7.6,
                 color=color, fontweight='bold', ha='left', va='center')


def draw(f, data, x, title, letter):
    d = data.sort_values(['both','schedule'], ascending=[False,True]).reset_index(drop=True)
    assert len(d) == d.schedule.nunique() == 220 and d.regular.sum()==30
    assert d.draws.eq(1000).all()
    d['rank'] = np.arange(1,len(d)+1)
    d['pct'] = 100*d.both/d.draws
    regular = d.loc[d.regular==1]
    best = regular[regular.both==regular.both.max()]
    assert d.iloc[0].selected_combined==1 and d.iloc[1].selected_band==1
    assert len(best)==(1 if letter=='a' else 2)
    panel(f,x-10.9,4.0,letter,title)
    a = axes(f,x,9.3,75.4,46.1)
    a.set_xscale('log')
    a.set_xlim(.83,260)
    ticks = [1,2,5,10,20,50,100,220]
    a.set_xticks(ticks,labels=ticks)
    a.minorticks_off()
    a.set_ylim(-5,101)
    a.set_yticks(np.arange(0,101,20))
    a.grid(axis='y',color=GRID,lw=.46)
    a.set_axisbelow(True)
    a.set_xlabel('Observed rank among 220 schedules',labelpad=2.5)
    if letter=='a':
        a.set_ylabel('Combined success (%)',labelpad=2)
    a.plot(d['rank'],d.pct,c=OTHER,lw=.85,zorder=1)
    # Partition rather than overplot, so one data symbol corresponds to each triple.
    filters = [d.selected_combined==1, d.selected_band==1, d.regular==1,
               (d.selected_combined+d.selected_band+d.regular)==0]
    assert np.all(np.sum(filters,axis=0)==1)
    for k,((name,marker,color,ms),mask) in enumerate(zip(DESIGNS,filters)):
        a.plot(d['rank'][mask],d.pct[mask],marker=marker,mfc=color,ms=ms,mec='white',
               mew=.46,ls='none',zorder=6-k,label=name)
    selected = [(d.iloc[0],0),(d.iloc[1],1)] + [(r,2) for _,r in best.iterrows()]
    for row,k in selected[:3]:
        label = f'{row.pct:.1f}%'
        shift = (6.3,1) if k<2 else (5.3,6.6)
        if k==2:
            label += '  best regular' + (' (tie)' if len(best)>1 else '')
        a.annotate(label,(row['rank'],row.pct),xytext=shift,textcoords='offset points',
                   va='center',ha='left',color=DESIGNS[k][2],fontsize=8.05,weight='bold',
                   bbox=dict(facecolor='white',pad=.48,edgecolor='none'))
    timelines(f,x+31.9,12.7,selected)
    a.text(.976,.32, f'{int((d.both==0).sum())} at zero',
           transform=a.transAxes,ha='right',va='center',fontsize=7.2,color=SLATE)
    return a


def main():
    df = pd.read_csv(ROOT/'schedule-audit'/'scn-all-triples.csv').query('budget == 600')
    f = canvas(76)
    a = draw(f,df[df.allowance=='shared'],12.7,'600 neurons, shared 3.68° allowance','a')
    draw(f,df[df.allowance=='own'],102.4,'600 neurons, schedule-specific allowance','b')
    handles,labels = a.get_legend_handles_labels()
    f.legend(handles,labels,loc='center',bbox_to_anchor=(.51,.057),frameon=False,
             ncols=4,fontsize=7.9,columnspacing=2.05,handletextpad=.30)
    save(f,3)


if __name__=='__main__':
    main()
