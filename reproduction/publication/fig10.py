"""Figure 10. Gene profiles, shared liver clock plane and external validation.

Rendering is independent of raw download or random draws. Check the source
transform against the archived centroids and the displayed expression table.
"""
import json

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Wedge
from matplotlib.lines import Line2D
from style import *

HERE = ROOT / 'extended-analyses' / 'cross-study'
EXPRESSION = Path(__file__).resolve().parent / 'data' / 'Figure-10ab-expression.csv'
STUDIES = ['GSE288579', 'GSE292219']
SENTINELS = ('Dbp', 'Per2', 'Arntl')
CMAP = LinearSegmentedColormap.from_list('expression', [BLUE, '#f9faf9', ORANGE], 257)
RANGE = 3
H = 179
W = 86
START = [1.5, 92.5]


def t(fig,x,y,s,sz=7.5,c=INK,ha='left',va='center',weight='normal',**kw):
    fig.text(x/180,1-y/H,s,fontsize=sz,color=c,va=va,ha=ha,weight=weight,**kw)


def line(fig,x,y,x1,y1,c=GRID,lw=.6):
    fig.add_artist(Line2D([x/180,x1/180],[1-y/H,1-y1/H],transform=fig.transFigure,
                          color=c,lw=lw,solid_capstyle='butt'))


def inputs():
    model = json.loads((HERE/'source-model.json').read_text())
    w = pd.read_csv(HERE/'source-weights.csv')
    genes = w.gene.tolist()
    loadings = w.pc_real.to_numpy()+1j*w.pc_imag.to_numpy()
    order = np.argsort(np.angle(loadings) % (2*np.pi))
    origin = model['centre_real']+1j*model['centre_imag']
    all_centres = pd.read_csv(HERE/'fig10-clock-centroids.csv')
    expr_rows = []
    for study in STUDIES:
        d = pd.read_csv(HERE/f'{study}-panel.csv.gz')
        d = d[d.hepatocyte.astype(bool) & ~d.panel_capped.astype(bool)]
        data = all_centres[all_centres.study==study].sort_values('zt')
        times = data.zt.to_numpy()
        assert d.groupby('zt').size().tolist()==data.n_cells.tolist()
        # Exact source transform, following transfer.project_external.
        size = d.total.to_numpy(float)[:,None]
        raw = np.log1p(d[genes].to_numpy(float)/size*1e4)
        depth = w.depth_intercept.to_numpy()+np.log10(size)*w.depth_slope.to_numpy()
        adj = (raw-depth-w.residual_mean.to_numpy())/w.residual_sd.to_numpy()
        harvest = np.stack([adj[d.zt.to_numpy()==zt].mean(axis=0) for zt in times])
        z = harvest @ loadings - origin
        np.testing.assert_allclose(z.real,data.pc1_frozen,atol=5.1e-7,rtol=0)
        np.testing.assert_allclose(z.imag,data.pc2_frozen,atol=5.1e-7,rtol=0)
        np.testing.assert_allclose(abs(z.mean()),data.offset_norm,atol=5.1e-7,rtol=0)
        np.testing.assert_allclose(abs(z-z.mean()).mean(),data.mean_loop_radius,atol=5.1e-7,rtol=0)
        # Row z scores used only for display. The clock coordinates still
        # use the unmodified, frozen source means, scales and loadings.
        scores = (harvest-harvest.mean(axis=0))/harvest.std(axis=0,ddof=0)
        assert np.isfinite(scores).all() and abs(scores).max()<=RANGE
        for r,i in enumerate(order):
            for j,zt in enumerate(times):
                expr_rows.append(dict(study=study,gene=genes[i],row=r+1,zt=int(zt),
                    count=int(data.n_cells.iloc[j]),source_x=w.pc_real.iloc[i],
                    source_y=w.pc_imag.iloc[i],mean_source_standardized=harvest[j,i],
                    z_across_six_harvests=scores[j,i],
                    labelled_maximum=int(genes[i] in SENTINELS and j==np.argmax(scores[:,i]))))
    return all_centres,pd.DataFrame(expr_rows)


def heatmap(fig,x,rows):
    matrix = rows.pivot(index='row',columns='zt',values='z_across_six_harvests')
    times = matrix.columns.values
    genes = list(rows.gene.unique())
    a = axes(fig,x+11,12,24,54)
    a.pcolormesh(np.arange(7),np.arange(19),matrix.to_numpy(),vmin=-RANGE,vmax=RANGE,
                 cmap=CMAP,edgecolors='white',linewidth=.35,antialiased=False)
    a.set(xlim=(0,6),ylim=(18,0))
    a.set_axis_off()
    t(fig,x+9.8,9.1,'ZT',7.25,SLATE,ha='right',weight='bold')
    for i,zt in enumerate(times):
        t(fig,x+13+i*4,9.1,str(zt),7.2,INK,ha='center')
    for j,g in enumerate(genes):
        hi = g in SENTINELS
        t(fig,x+9.8,13.5+j*3,g,7.1,INK,ha='right',weight='bold' if hi else 'normal',style='italic')
        if hi:
            jmax = matrix.to_numpy()[j].argmax()
            a.scatter(jmax+.5,j+.5,s=10,lw=.6,edgecolors=INK,facecolors='white')


def loop(fig,x,idx,dat):
    # Equal numerical units on both axes within each cohort.
    xy = dat[['pc1_frozen','pc2_frozen']].to_numpy()
    centre = xy.mean(axis=0)
    times = dat.zt.to_numpy()
    left = [-5.15,-1.53][idx]
    bottom = [-.78,-1.03][idx]
    span = [8.45,2.96][idx]
    a = axes(fig,x+42,11,43,30)
    a.set(xlim=(left,left+span),ylim=(bottom,bottom+span*30/43))
    a.set_aspect('equal', adjustable='box')
    a.set_xticks([[-4,-2,0,2],[-1,0,1]][idx])
    a.set_yticks([[0,2,4],[-.5,0,.5]][idx])
    a.tick_params(labelsize=7.1,length=1.9)
    a.set_xlabel('Clock axis 1',fontsize=7.3,labelpad=1.6)
    a.fill(*xy.T,color=MINT,ec=TEAL,lw=1.13,joinstyle='round',zorder=1)
    for i in (0,3):
        p,q = xy[i],xy[(i+1)%6]
        a.annotate('',xy=.36*p+.64*q,xytext=.51*p+.49*q,
                 arrowprops=dict(arrowstyle='-|>',color=TEAL,shrinkA=0,shrinkB=0,
                                 mutation_scale=8,lw=1),zorder=2)
    a.annotate('',xy=centre,xytext=(0,0),
               arrowprops=dict(arrowstyle='->',color=ORANGE,lw=1,ls=(0,(2,1)),
                               mutation_scale=6,shrinkA=2.5,shrinkB=3),zorder=2)
    for pt,label,m,c,sz in [((0,0),'Source origin','+',INK,45),
                             (centre,'Study centre','X',ORANGE,25)]:
        a.scatter(*pt,marker=m,s=sz,c=c,lw=1.4 if m=='+' else .6,
                  edgecolors=None if m=='+' else 'white',zorder=5,label=label)
    a.scatter(*xy.T,marker='o',c=TEAL,s=21,edgecolors='white',lw=.65,zorder=4)
    offsets = [[(2,-6),(10,-3),(9,4),(0,7),(-6,7),(-9,5)],
               [(0,-7),(8,2),(2,7),(0,7),(-10,4),(-3,-7)]][idx]
    for p,zt,off in zip(xy,times,offsets):
        a.annotate(str(zt),p,xytext=off,textcoords='offset points',ha='center',va='center',
                   weight='bold',color=TEAL,fontsize=7.2)
    t(fig,x+41,9.1,'Clock axis 2',7.2,SLATE)
    t(fig,x+85.5,9.1,'Harvests (ZT)',7.2,TEAL,ha='right',weight='bold')
    a.legend(loc='center',bbox_to_anchor=(.5,-.34),ncols=2,fontsize=7.15,
             columnspacing=.8,handletextpad=.3,handlelength=.9,borderpad=0)
    t(fig,x+63.5,55.8,'Offset %.2f   ·   mean radius %.2f' % (
        dat.offset_norm.iloc[0],dat.mean_loop_radius.iloc[0]),7.45,INK,'center',weight='bold')
    t(fig,x+41,60.8,'Gene z',7.2,SLATE)
    cb = axes(fig,x+54,59.65,25,2.3)
    cb.pcolormesh(np.linspace(-RANGE,RANGE,129),[0,1],np.linspace(-RANGE,RANGE,128)[None,:],
                  cmap=CMAP,vmin=-RANGE,vmax=RANGE,edgecolors='face',linewidth=.28,antialiased=False)
    cb.set_axis_off()
    t(fig,x+53,60.8,'−3',7.1,BLUE,'right')
    t(fig,x+80,60.8,'+3',7.1,ORANGE)
    fig.add_artist(Line2D([(x+43)/180],[1-65/H],transform=fig.transFigure,
        marker='o',markerfacecolor='white',markeredgecolor=INK,markeredgewidth=.6,ms=3.3))
    t(fig,x+46,65,'Maximum for each bold gene',7.1,SLATE)


def dial(a,cx,cy,counts,times,success,col):
    """24-h clock with harvests on the rim and success as the inner gauge."""
    R,G=8.7,6.1
    a.add_patch(Circle((cx,cy),R,fc='none',ec='#B9C9D0',lw=.9,zorder=1))
    a.add_patch(Wedge((cx,cy),G,0,360,width=1.15,fc='#E6ECEF',lw=0,zorder=1))
    if success:
        a.add_patch(Wedge((cx,cy),G,-90,-90+360*success,width=1.15,fc=col,lw=0,zorder=2))
    label=f'{success*100:.2f}'.rstrip('0').rstrip('.')+'%'
    a.text(cx,cy,label,ha='center',va='center',fontsize=7.4 if len(label)<6 else 7.1,color=col,weight='bold',zorder=5)
    for hr in times:
        ang=2*np.pi*hr/24
        px,py=cx+R*np.sin(ang),cy-R*np.cos(ang)
        if hr in counts:
            # Area is proportional to the allocated count.
            size=1.5*np.sqrt(counts[hr]/100)
            a.add_patch(Circle((px,py),size,fc=col,ec='white',lw=.6,zorder=4))
            out=R+size+1.75
            tx,ty=cx+out*np.sin(ang),cy-out*np.cos(ang)
            if np.cos(ang)<-.8:  # beside the lowest dots, clear of the counts below
                tx,ty=px+np.sign(np.sin(ang))*(size+2),py+.5
            a.text(tx,ty,str(hr),ha='center',va='center',fontsize=7.1,color=col,zorder=5)
        else:
            a.add_patch(Circle((px,py),.55,fc='white',ec='#9FB3BC',lw=.7,zorder=3))


def plan(fig,x,idx,dat,d):
    a=axes(fig,x,75.5,W,62)
    a.set(xlim=(0,W),ylim=(62,0));a.set_aspect('equal');a.set_axis_off()
    def put(x,y,s,size=7.35,c=INK,ha='center',w='normal',**kw):
        a.text(x,y,s,fontsize=size,color=c,ha=ha,va='center',weight=w,**kw)
    title='300 nuclei' if idx==0 else '300 cells'
    panel(fig,x,71.8,'cd'[idx],'Three harvests, '+title)
    t(fig,x+W,71.8,'24 h vs constant and 12 h',7.5,SLATE,'right')
    centres=[23.5,49,73.2]
    for i,mode in enumerate(['Frozen origin','Profiled origin, Wald']):
        z=d[d.analysis==mode].set_index('rule')
        assert z.replays.eq(2000).all()
        grids=z.loc[['Eight-hour early','Eight-hour late']]
        assert z.loc['Best regular'].zt in grids.zt.to_list()
        assert z.loc['Best regular'].joint_distant==grids.set_index('zt').loc[z.loc['Best regular'].zt].joint_distant
        cy=16.8+i*29.6
        put(0,cy-1.6,['Frozen','Profiled'][i],7.5,INK,'left','bold')
        put(0,cy+1.7,'origin',7.5,INK,'left','bold')
        for j,rule in enumerate(['Forecast','Eight-hour early','Eight-hour late']):
            row=z.loc[rule]
            best=j and row.zt==z.loc['Best regular'].zt
            col=TEAL if not j else SLATE
            counts=dict(zip(map(int,row.zt.split()),map(int,row.cell_counts.split())))
            assert sum(counts.values())==300
            if not i:
                put(centres[j],1.6,['PPS forecast','8-h grid 1','8-h grid 2'][j],7.5,col,w='bold' if not j else 'normal')
            dial(a,centres[j],cy,counts,list(map(int,dat.zt)),row.joint_distant,col)
            note=' / '.join(str(counts[h]) for h in sorted(counts)) if len(set(counts.values()))>1 else '100 each'
            put(centres[j],cy+14.3,note+(' *' if best else ''),7.1,col)
        avg=z.loc['Fixed eight-hour average'].joint_distant
        np.testing.assert_allclose(avg,z.loc[['Eight-hour early','Eight-hour late']].joint_distant.mean())
        mid=(centres[1]+centres[2])/2
        put(mid,cy+11.4,'mean',7,SLATE)
        put(mid,cy+14.3,f'{avg*100:g}%',7.1,SLATE)


def prediction(fig,x,idx,d):
    p=d.sort_values('withheld_zt')
    errors=p[['mse_constant','mse_12h']].to_numpy()
    for row in p.itertuples():
        assert row.withheld_zt not in list(map(int,row.training_zt.split()))
        assert row.training_counts=='100 100 100'
    ratio=p.mse_24h.to_numpy()[:,None]/errors
    successes=(ratio<1).all(axis=1)
    np.testing.assert_array_equal(successes,p.better_than_both)
    assert p.draws.eq(2000).all()
    assert successes.sum()==[6,5][idx]
    panel(fig,x,142.2,'ef'[idx],'Predicting harvests withheld from '+['nuclei','whole cells'][idx])
    a=axes(fig,x+10,152.3,75,20.0)
    a.set(xlim=(-.52,5.52),ylim=(-.08,2))
    a.set_xticks(range(6),labels=[f'ZT{h}' for h in p.withheld_zt])
    a.set_yticks([0,.5,1,1.5,2],labels=['0','0.5','1','1.5','2'])
    a.set_ylabel('MSE ratio (24 h / rival)',fontsize=7.4,labelpad=1)
    a.axhspan(-.08,1,color=MINT,lw=0,zorder=0)
    a.axhline(1,c=SLATE,lw=.7,ls=(0,(3,2)))
    for i,(u,v) in enumerate(ratio):
        a.plot([i-.09,i+.09],[u,v],color='#9CB6C1',lw=1.05,zorder=2)
    avg=p.mse_24h.mean()/errors.mean(axis=0)
    for j,(m,col,rule) in enumerate([('o',TEAL,'constant'),('D',PURPLE,'12 h')]):
        a.scatter(np.arange(6)+(-.09 if not j else .09),ratio[:,j],
                  s=23 if not j else 19,marker=m,edgecolors='white',lw=.5,color=col,
                  label=f'vs {rule}  ({avg[j]:.2f}× overall)',zorder=3)
    a.legend(loc='center',bbox_to_anchor=(.5,1.235),fontsize=7.45,handlelength=1,ncols=2,
             handletextpad=.25,columnspacing=1.7,borderaxespad=0)


def main():
    centres,genes=inputs()
    pd.testing.assert_frame_equal(genes,pd.read_csv(EXPRESSION),rtol=1e-9,atol=1e-11)
    table=pd.read_csv(HERE/'study-results.csv')
    predictions=pd.read_csv(HERE/'library-predictions.csv')
    fig=canvas(H)
    for j,study in enumerate(STUDIES):
        xx=START[j]
        d=centres[centres.study==study].sort_values('zt')
        name=['Liver nuclei','Whole liver cells'][j]
        assay=['10x multiome','Parse scRNA-seq'][j]
        panel(fig,xx,3.7,'ab'[j],f'{name}  ·  {d.n_cells.sum():,}')
        t(fig,xx+W,3.9,assay+'   '+study,7.35,SLATE,'right')
        heatmap(fig,xx,genes[genes.study==study])
        loop(fig,xx,j,d)
        def keep(df):
            return df[(df.study==study)&(df.population=='Hepatocyte-enriched')&(df.budget==300)]
        plan(fig,xx,j,d,keep(table))
        prediction(fig,xx,j,keep(predictions))
        for y in [68.4,138.4]:
            line(fig,xx,y,xx+W,y)
    save(fig,10)


if __name__=='__main__':
    main()
