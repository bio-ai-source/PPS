"""Figure 10. Gene profiles, shared liver clock plane and external validation.

Rendering is independent of raw download or random draws. Check the source
transform against the archived centroids and the displayed expression table.
"""
import json

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from style import *

HERE = ROOT / 'extended-analyses' / 'cross-study'
EXPRESSION = Path(__file__).resolve().parent / 'data' / 'Figure-10ab-expression.csv'
STUDIES = ['GSE288579', 'GSE292219']
SENTINELS = ('Dbp', 'Per2', 'Arntl')
CMAP = LinearSegmentedColormap.from_list('expression', [BLUE, '#f9faf9', ORANGE], 257)
RANGE = 3
H = 162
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
    a.axhline(0,color=GRID,lw=.5,zorder=0)
    a.axvline(0,color=GRID,lw=.5,zorder=0)
    a.fill(*xy.T,color=MINT,ec=TEAL,lw=1.13,zorder=1)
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


def plan(fig,x,idx,dat,d):
    a=axes(fig,x,76,W,37.8)
    a.set(xlim=(0,W),ylim=(37.8,0));a.set_axis_off()
    def put(x,y,s,size=7.35,c=INK,ha='center',w='normal',**kw):
        a.text(x,y,s,fontsize=size,color=c,ha=ha,va='center',weight=w,**kw)
    title='300 nuclei' if idx==0 else '300 cells'
    panel(fig,x,71.8,'cd'[idx],'Three harvests, '+title)
    t(fig,x+W,71.8,'24 h vs constant and 12 h',7.5,SLATE,'right')
    put(0,1.55,'Origin',7.2,SLATE,'left','bold')
    put(12.4,1.55,'Plan',7.2,SLATE,'left','bold')
    put(29,1.55,'ZT',7.2,SLATE,'left','bold')
    xx = np.arange(6)*5.15+35
    for xm,hr in zip(xx,dat.zt):
        put(xm,1.55,str(hr),7.25,INK)
    put(68.6,1.55,'Success',7.2,SLATE,w='bold')
    put(80.8,1.55,'8-h mean',7.2,SLATE,w='bold')
    a.plot([0,W],[3.85,3.85],c=GRID,lw=.65)
    for i,mode in enumerate(['Frozen origin','Profiled origin, Wald']):
        z=d[d.analysis==mode].set_index('rule')
        assert z.replays.eq(2000).all()
        grids=z.loc[['Eight-hour early','Eight-hour late']]
        assert z.loc['Best regular'].zt in grids.zt.to_list()
        assert z.loc['Best regular'].joint_distant==grids.set_index('zt').loc[z.loc['Best regular'].zt].joint_distant
        y0=6.8+i*16.3
        put(0,y0,['Frozen','Profiled'][i],7.45,INK,'left','bold')
        for j,rule in enumerate(['Forecast','Eight-hour early','Eight-hour late']):
            y=y0+j*5.1
            row=z.loc[rule]
            best=j and row.zt==z.loc['Best regular'].zt
            col=TEAL if not j else INK
            if not j:
                a.add_patch(Rectangle((11.8,y-2.25),62.5,4.5,lw=0,color=MINT))
            put(12.4,y,['PPS forecast','8-h grid 1','8-h grid 2'][j]+('*' if best else ''),7.2,col,
                'left','bold' if not j else 'normal')
            counts=dict(zip(map(int,row.zt.split()),map(int,row.cell_counts.split())))
            assert sum(counts.values())==300
            for pos,hr in zip(xx,dat.zt):
                if hr in counts:
                    put(pos,y,str(counts[hr]),7.2,col,w='bold' if not j else 'normal')
                else:
                    a.scatter(pos,y+0.15,s=3.6,c='#b2c6cc',lw=0)
            put(73.5,y,f'{row.joint_distant*100:.2f}'.rstrip('0').rstrip('.')+'%',7.35,col,
                'right','bold' if not j else 'normal')
        avg=z.loc['Fixed eight-hour average'].joint_distant
        np.testing.assert_allclose(avg,z.loc[['Eight-hour early','Eight-hour late']].joint_distant.mean())
        a.plot([74.1,74.8,74.8,74.1],[y0+4.4,y0+4.4,y0+10.9,y0+10.9],lw=.65,color=SLATE)
        put(81,y0+7.65,f'{avg*100:g}%',7.3,SLATE)
        if not i:a.plot([0,W],[20.04,20.04],lw=.55,color=GRID)
    t(fig,x,115.6,'Entries give counts per ZT.  * Grid selected by the source forecast.',7.2,SLATE)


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
    panel(fig,x,122.4,'ef'[idx],f'24-h model has lowest error at {successes.sum()} of 6 harvests')
    a=axes(fig,x+10,132.6,75,22.0)
    a.set(xlim=(-.52,5.52),ylim=(0,2))
    a.set_xticks(range(6),labels=[f'ZT{h}' for h in p.withheld_zt])
    a.set_yticks([0,.5,1,1.5,2],labels=['0','0.5','1','1.5','2'])
    a.set_ylabel('MSE ratio (24 h / rival)',fontsize=7.4,labelpad=1)
    a.axhspan(0,1,color=MINT,zorder=0)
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
        for y in [68.4,118.9]:
            line(fig,xx,y,xx+W,y)
    save(fig,10)


if __name__=='__main__':
    main()
