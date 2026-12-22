"""PPS readouts, axial aliasing, information and observed sampling calendars."""
import sys
from style import *
from matplotlib.patches import Ellipse, Circle, Rectangle, FancyArrowPatch, Arc
sys.path.insert(0,str(ROOT/'rpe1-biology'))
sys.path.insert(0,str(ROOT.parent/'src'))
from common import ARCHIVES, _read_archive
import ppsdesign as pps

H=139
f=canvas(H)
cv=axes(f,0,0,180,H)
cv.set(xlim=(0,180),ylim=(H,0));cv.axis('off')
def txt(x,y,s,size=7.7,c=INK,b=False,ha='center',**kw):
    cv.text(x,y,s,fontsize=size,ha=ha,color=c,weight='bold' if b else 'normal',va='center',linespacing=1.08,**kw)
def rule(x1,y1,x2,y2,col=GRID,lw=.65,**kw):
    cv.plot([x1,x2],[y1,y2],lw=lw,color=col,**kw)
def arrow(xy,xy2,c=INK,lw=1,ms=6,**kw):
    cv.add_patch(FancyArrowPatch(xy,xy2,arrowstyle='-|>',color=c,lw=lw,mutation_scale=ms,shrinkA=0,shrinkB=0,**kw))

def readouts():
    panel(f,1.6,3.5,'a','How single-cell snapshots encode phase')
    txt(23.2,10.3,'RPE1 cell cycle',8.5,BLUE,True)
    txt(62.1,10.3,'Mouse SCN clock',8.5,TEAL,True)
    txt(23.2,15.2,'354 cells at 4 h',7.6)
    txt(62.1,15.2,'12 neuronal collections',7.6)
    z=np.array([t[48] for t in _read_archive(ARCHIVES['test'],'test').values() if len(t)>=124])
    m=z.mean(0)
    lam,vec=np.linalg.eigh(np.cov(z.T))
    u=vec[:,1]
    theta=np.degrees(np.arctan2(u[1],u[0]))%180
    assert len(z)==354 and np.isclose(theta,29.706862,atol=.0001)
    ax=axes(f,11.45,20.1,28.6,28.6)
    ax.scatter(*z.T,s=4.7,color=BLUE,lw=0,alpha=.44)
    ax.add_patch(Ellipse(m,*3*np.sqrt(lam[::-1]),angle=theta,ec=BLUE,fc='none',lw=1.1))
    ax.plot(*np.array([m-.26*u,m+.26*u]).T,color=INK,lw=1.35)
    ax.set(xlim=(-.08,.8),ylim=(.29,1.17),xticks=[0,.4,.8],yticks=[.4,.7,1],xlabel='Geminin',ylabel='Cdt1')
    ax.yaxis.set_label_coords(-.251,.51)
    ax.tick_params(labelsize=7,length=2,pad=1.3)
    d=pd.read_csv(ROOT/'seq-circadian/results/collections.csv')
    d=d[(d.dataset=='SCN neuron')&(d.plane=='dynamic')]
    assert len(d)==12 and d.n.sum()==11602
    x,y=62.1,35.25
    for r in (.25,.5):
        cv.add_patch(Circle((x,y),r*25,fc='none',ec='#C0CFD6',lw=.6,ls=(0,(2,1.6))))
    rule(x-15,y,x+15,y);rule(x,y-15,x,y+15)
    for _,row in d.sort_values('p_cell').iterrows():
        ang=np.radians(row.mean_angle)
        xp,yp=x+25*row.mean_radius*np.cos(ang),y-25*row.mean_radius*np.sin(ang)
        t=int(row.time)
        if t in (14,18,54):
            arrow((x,y),(xp,yp),TEAL,1.25,6.4,zorder=4)
            dx,dy={14:(-3.5,-2.3),18:(-4.0,3.1),54:(-.8,3.3)}[t]
            txt(xp+dx,yp+dy,f'CT{t}',7.15,TEAL,True,ha='center')
        else:
            rule(x,y,xp,yp,'#99ABB4',.85)
            cv.add_patch(Circle((xp,yp),.62,fc=SLATE,ec='none',zorder=2))
    cv.add_patch(Circle((x,y),.69,fc=INK,ec='white',lw=.45,zorder=5))
    txt(x,53.75,'18-gene plane',8)
    for x,c,A,lab in [(9.9,BLUE,180,'Axis repeats at 180°'),(49.6,TEAL,360,'Mean repeats at 360°')]:
        y=62.8
        t=np.linspace(0,np.radians(A-16),101)
        u,v=x+3.5*np.cos(t),y-3.5*np.sin(t)
        cv.plot(u,v,color=c,lw=.88)
        arrow((u[-6],v[-6]),(u[-1],v[-1]),c,.78,5.25)
        if A==180:rule(x-3.4,y,x+3.4,y,c,1.35)
        else:arrow((x,y),(x+2,y-1.9),c,1.1,5)
        txt(x+5.3,y,lab,7.9,c,True,ha='left')

def alias():
    panel(f,84.5,3.5,'b','Moving one harvest separates two rates')
    txt(85.2,10.2,'Gaussian snapshots',7.55,SLATE,False,'left')
    xs=[110.4,129.9,149.4,168.9]
    cv.add_patch(Rectangle((120.4,13),19,43.2,fc=MINT,ec='none',zorder=0))
    arrow((149.4,14.1),(130,14.1),TEAL,1.05,6.2,connectionstyle='arc3,rad=0.23')
    txt(139,8.3,'Move the middle collection',7.5,TEAL,True)
    for j,(x,t) in enumerate(zip(xs,[0,.75,3,6])):
        txt(x,17,['0 h','45 min','3 h','6 h'][j],8.25,TEAL if j==1 else INK,True)
        for i,(rate,c,y) in enumerate([(-18,BLUE,27),(42,ORANGE,43.8)]):
            angle=75+rate*t
            theta=np.radians(angle)
            for k,al in [(1.0,.10),(.72,.18),(.43,.33)]:
                cv.add_patch(Ellipse((x,y),14.3*k,5.8*k,angle=-angle,fc=c,ec=c,lw=.55,alpha=al))
            cv.add_patch(Ellipse((x,y),14.3,5.8,angle=-angle,fc='none',ec=c,lw=.6,alpha=.77))
            u=7.7*np.cos(theta);v=-7.7*np.sin(theta)
            rule(x-u,y-v,x+u,y+v,c,1.35)
        txt(x,53.35,('45° apart' if j==1 else 'Match'),7.4,TEAL if j==1 else SLATE,j==1)
    for y,lbl,rate,c in [(27,'Rate 1','−18°/h',BLUE),(43.8,'Rate 2','+42°/h',ORANGE)]:
        txt(86,y-2,lbl,7.8,c,True,'left')
        txt(86,y+2.3,rate,8.15,c,True,'left')
    txt(85.2,60.1,'Relative turn',7.8,INK,True,'left')
    for x,t in zip(xs,[0,45,180,360]):
        txt(x,60.1,f'{t}°',8.3,TEAL if t==45 else INK,True)
    txt(85.2,65.25,'A 60°/h gap adds half a turn every 3 h.',7.9,SLATE,False,'left')

def divergence():
    panel(f,1.6,74,'c','Separation at 100 cells per visit')
    d=pd.read_csv(ROOT/'concept-figure/concept-source-data.csv')
    tab=d.loc[d.panel=='c']
    r=d[d.schedule=='Middle visit at 45 min'].iloc[0]
    g=tab.rate_difference_deg_h.to_numpy()
    lower=pps.psi_needed(.8,.05,'cap')/2
    normal=pps.psi_needed(.8,.05,'np')/2
    ax=axes(f,16,87.5,77,39.7)
    ax.set_yscale('log')
    floor=.01
    ax.axhspan(floor,lower,color='#FBEDE6',lw=0,zorder=0)
    ax.axhline(normal,color=SLATE,lw=.88,ls=(0,(1.6,1.7)))
    for j,(field,c,ls,lab) in enumerate([('equal_kl_nats',SLATE,(0,(3,2)),'0, 3, 6 h'),('moved_kl_nats',TEAL,'-','0, 0.75, 6 h')]):
        y=tab[field].to_numpy()
        ax.plot(g,np.maximum(y,floor),lw=[1.18,1.55][j],ls=ls,color=c,label=lab)
        x=6+32*j
        rule(x,81,x+8.2,81,c,1.4,ls=ls)
        txt(x+10.2,81,lab,8.15,c,True,'left')
    worst=r.hardest_rival_deg_h
    pilot=pd.read_csv(ROOT.parent/'examples/rpe1-pilot-anisotropy.csv')
    t=np.array([0,.75,6]); w=pps.angular_information(np.full(3,100),np.interp(t,pilot.time,pilot.anisotropy))
    exact=pps.closest_kl(np.array([np.deg2rad(worst)]),t,w)[0]
    assert np.allclose(pps.closest_kl(np.deg2rad(g),t,w),tab.moved_kl_nats)
    ax.plot(worst,exact,'o',mfc='white',mec=TEAL,mew=1.15,ms=4.5,zorder=6)
    ax.annotate(f'{worst:.1f}°/h',xy=(worst,exact),xytext=(worst,8.8),fontsize=7.2,color=TEAL,fontweight='bold',ha='center',
                arrowprops=dict(arrowstyle='-',color=TEAL,lw=.6))
    ax.text(89,6.9,'3.09 nats',ha='center',fontsize=7.2,color=SLATE)
    ax.text(90,.14,'Below 80%\npower bound',color='#974321',fontsize=7.35,ha='center',va='center')
    for x in [60,120,180]:
        ax.scatter(x,floor,marker='v',color=ORANGE,s=22,zorder=8,lw=0,clip_on=False)
    cv.scatter(76,81,marker='v',color=ORANGE,s=22,lw=0)
    txt(78.7,81,'Alias',7.9,ORANGE,True,'left')
    ax.set(xlim=(0,180),ylim=(floor,2400),xticks=range(0,181,30),yticks=[.01,.1,1,10,100,1000],
           yticklabels=['0.01','0.1','1','10','100','1,000'],xlabel='Rate difference (°/h)',ylabel='Minimum KL divergence (nats)')
    ax.grid(axis='y',lw=.43); ax.minorticks_off()

def survey():
    panel(f,101.5,74,'d','Harvests in 35 GEO time courses')
    d=pd.read_csv(ROOT/'design-survey/results/arms.csv')
    for x,y,k,label in [(103,82,'equal','Equal'),(143,82,'irregular','Irregular'),(103,119,'lattice','Repeated step'),(143,119,'geometric','Geometric')]:
        q=d[d.schedule_class==k].sort_values(['n_times','lattice_gap_h','accession'])
        col=BLUE if x==103 else SLATE
        txt(x,y,f'{label}  ({len(q)})',7.85,col,True,'left')
        for i,row in enumerate(q.itertuples()):
            times=np.fromstring(row.times_h,sep=';')
            ts=(times-times[0])/(times[-1]-times[0]); yy=y+4+1.98*i
            rule(x,yy,x+32.3,yy,'#B4C5CE',.5)
            for tt in ts:
                xx=x+32.3*tt
                rule(xx,yy-.65,xx,yy+.65,col,.95)
            if row.lattice_gap_h==24:
                cv.add_patch(Circle((x+34.7,yy),.62,fc=ORANGE,ec='none'))
    cv.add_patch(Circle((103.5,135.15),.8,fc=ORANGE,ec='none'))
    txt(105.8,135.15,'24-h common step in 21 of 35 studies',7.7,INK,False,'left')
    assert (d.lattice_gap_h==24).sum()==21
if __name__=='__main__':
    readouts(); alias(); divergence(); survey()
    rule(1.8,69.6,178.5,69.6,'#B9C9D0')
    save(f,1)
