"""Draw Fig. 11 from the additional file tables. Run offline from any directory."""
from pathlib import Path
import sys
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Polygon
from analysis import OUT, STUDIES, GROUPS, scn, liver, align_harvests

INK,TEAL,BLUE,ORANGE = '#142F41','#00796F','#3565A2','#C65B2B'
PURPLE,GOLD='#805797','#D5982F'
SLATE,GRID,MINT='#617584','#DBE4E8','#E4F3EF'
W,H=180,160
mpl.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'pps-figures',
                     'font.family':'sans-serif','font.sans-serif':['Liberation Sans','Arial','DejaVu Sans'],
                     'font.size':8, 'text.color':INK})
f=plt.figure(figsize=(W/25.4,H/25.4))
a=f.add_axes([0,0,1,1]); a.set(xlim=(0,W),ylim=(H,0)); a.axis('off')
def txt(x,y,t,s=8,c=INK,b=False,h='center',**kw):
    a.text(x,y,t,fontsize=s,color=c,ha=h,va='center',weight='bold' if b else 'normal',
           linespacing=1.12,zorder=9,**kw)
def header(x,y,k,t):
    txt(x,y,k,11,b=True,h='left'); txt(x+6,y,t,9.2,b=True,h='left')
def line(x1,y1,x2,y2,c=GRID,w=.6,**kwargs):
    a.plot([x1,x2],[y1,y2],lw=w,color=c,**kwargs)
def dot(x,y,r,c,ec='none',lw=.55,z=4):
    a.add_patch(Circle((x,y),r,facecolor=c,edgecolor=ec,lw=lw,zorder=z))
def box(x,y,w,h,c):
    a.add_patch(Rectangle((x,y),w,h,facecolor=c,edgecolor='none',zorder=0))
def neuron(rows):
    header(1.2,3.1,'a','Mouse SCN   |   Moving the first harvest resolves a 30-h alternative')
    txt(178,3.4,'600 neurons   ·   1,000 replays',7.6,SLATE,h='right')
    txt(2,10,'Design',7.5,SLATE,True,'left')
    txt(53,10,'Harvest time (CT)',7.5,SLATE,True)
    x0,wide=90,81
    for x,col,t in [(x0,TEAL,'Joint success'),(x0+23,ORANGE,'Compatible with 30 h'),(x0+56,'#E3E9EC','Not localized')]:
        box(x,8.8,2.6,2.4,col); txt(x+3.6,10,t,7.4,h='left')
    def axis(t): return 32.6+(t-14)*1.16
    for i,r in enumerate((rows[2],rows[0],rows[1])):
        y=17+8*i
        col=[SLATE,BLUE,TEAL][i]
        txt(2,y,['Best regular','Band PPS','PPS forecast'][i],8.1,col,True,'left')
        line(axis(14),y,axis(58),y,'#AABAC4',.7)
        for ct in range(14,59,4):
            if str(ct) in r['ct'].split('-'):
                dot(axis(ct),y,2.55,col,'white',.5)
                txt(axis(ct),y,str(ct),7.25,'white',True)
            else: dot(axis(ct),y,.49,'#AABAC4')
        n=r['replays']; good,rem=r['localized_excluding_30h']/n,r['localized_compatible_30h']/n
        box(x0,y-2.7,wide,5.4,'#E3E9EC')
        box(x0,y-2.7,wide*good,5.4,TEAL)
        box(x0+wide*good,y-2.7,wide*rem,5.4,ORANGE)
        txt(x0+wide*good/2,y,f'{100*good:.1f}%',8.6,'white',True)
        if rem>.05: txt(x0+wide*(good+rem/2),y,f'{100*rem:.1f}%',8,'white',True)
        else: txt(x0+wide*(good+rem)+1.2,y,f'{100*rem:.1f}%',8,ORANGE,True,'left')
        lost=1-good-rem
        if lost>.1: txt(x0+wide*(1-lost/2)+(3 if rem<.05 else 0),y,f'{100*lost:.1f}%',7.6,SLATE)
        else: txt(x0+wide+1.2,y,f'{100*lost:.1f}%',7.6,SLATE,h='left')
    line(1.3,38.2,178.7,38.2,'#BBCBD2')
def dial(x,y,r,times,c):
    """Six sampled positions on a 24-h clock, with the chosen harvests joined."""
    a.add_patch(Circle((x,y),r,fc='white',ec='#AABBC4',lw=.72,zorder=1))
    t=np.arange(6)*np.pi/3
    ps=np.c_[x+r*np.sin(t),y-r*np.cos(t)]
    a.add_patch(Polygon(ps[np.array(times)//4],closed=True,ec=c,lw=1,fc=mpl.colors.to_rgba(c,.12),zorder=2))
    for j,(xx,yy) in enumerate(ps):
        dot(xx,yy,.85 if 4*j in times else .55,c if 4*j in times else 'white',c if 4*j in times else SLATE)
def clock(x,y,r,g,c):
    dial(x,y,r,[0,*np.cumsum([int(v) for v in g.split('-')])[:2]],c)
def liver_panel(rows,summary):
    classes=[(range(12),TEAL,'o'),(range(12,18),PURPLE,'^'),(range(18,20),SLATE,'s')]
    txt(1.6,43.6,'Mouse liver',9.2,INK,True,'left')
    txt(1.6,49.4,'Gaps between harvests',7.4,SLATE,h='left')
    for (members,col,m),g,y in zip(classes,GROUPS,(60.4,76.0,91.4)):
        clock(8.6,y,5.3,g,col)
        a.plot(18.2,y-2.1,m,ms=5,color=col,mec='white',mew=.4)
        txt(20.8,y-2.1,g.replace('-',', ')+' h',7.6,col,True,'left')
        txt(17,y+2.1,{0:'Maximin PPS',12:'Clustered',18:'Regular grid'}[members[0]],7.4,col,h='left')
    for j,s in enumerate(STUDIES):
        x0,y0,w,h=54+66*j,49.2,41,46
        header(x0-9,43.6,'bc'[j],['10x nuclei','Parse whole cells'][j])
        txt(x0+w,43.8,s,7.25,SLATE,h='right')
        p=f.add_axes([x0/W,1-(y0+h)/H,w/W,h/H])
        p.set(xlim=(-4.6,6.6),ylim=(-1.45,2.65))
        p.add_patch(Rectangle((0,0),6.6,2.65,fc=MINT,lw=0,zorder=0))
        p.axhline(0,color='#9AAEB9',lw=.75,zorder=1); p.axvline(0,color='#9AAEB9',lw=.75,zorder=1)
        p.spines[['top','right']].set_visible(False); p.spines[['left','bottom']].set_color(SLATE); p.spines[['left','bottom']].set_linewidth(.7)
        p.set_xticks([-4,-2,0,2,4,6],['−4','−2','0','2','4','6']); p.set_yticks([-1,0,1,2],['−1','0','1','2'])
        p.tick_params(length=2,width=.6,color=SLATE,labelsize=7.4,labelcolor=INK,pad=2)
        p.set_xlabel('Fit, log$_{\\mathregular{2}}$ (best rival MSE / 24-h MSE)',fontsize=7.6,color=INK,labelpad=2)
        p.set_ylabel('Prediction, log$_{\\mathregular{2}}$ ratio',fontsize=7.6,color=INK,labelpad=2)
        for (members,col,m),g,y in zip(classes,GROUPS,(60.4,76.0,91.4)):
            for k in members:
                r=rows[k]; v=(r[s+'_train_log2_ratio'],r[s+'_test_log2_ratio'])
                assert r['gaps_h']==g and r[s+'_joint']==(min(v)>1e-9)
                if r['joint_in_both_studies']: p.plot(*v,'o',ms=8.6,mfc='none',mec=GOLD,mew=1.15,zorder=5)
                p.plot(*v,m,ms=5.2,color=col,mec='white',mew=.45,zorder=6)
            q=next(v for v in summary if v['study']==s and v['gaps_h']==g)
            txt(x0+w+9.3,y-2.1,f"{q['both']}/{q['triples']}",9.4,col,True)
            txt(x0+w+9.3,y+2.2,f"{100*q['both']/q['triples']:.1f}%".replace('.0%','%'),7.3,SLATE)
        txt(x0+w+9.3,50.8,'Both favour\n24 h',7.3,INK)
    shared=[r for r in rows if r['joint_in_both_studies']]
    assert len(shared)==8 and all(r['gaps_h']==GROUPS[0] for r in shared)
    y=118
    a.plot(3.4,y-8.6,'o',ms=6.6,mfc='none',mec=GOLD,mew=1.15)
    txt(6.6,y-8.6,'Eight timings met both criteria in both studies',7.8,INK,True,'left')
    txt(2,y+7.2,'ZT in b',7.2,SLATE,h='left'); txt(2,y+10.7,'ZT in c',7.2,SLATE,h='left')
    for i,r in enumerate(shared):
        x=22+20.8*i; at=[4*(int(v)-1) for v in r['positions'].split('-')]
        dial(x,y,4.2,at,TEAL)
        txt(x,y+7.2,', '.join(str(v+2) for v in at),7.3,INK); txt(x,y+10.7,', '.join(str(v+3) for v in at),7.3,INK)
    line(1.3,131,178.7,131,'#BBCBD2')
def harmonics():
    header(1.3,135.2,'d','A 4-h shift separates daily and 6-h waves')
    for x,col,s,ls in [(114,TEAL,'24 h','-'),(135,ORANGE,'6 h',(0,(2.7,1.6)))]:
        line(x,135.2,x+6.7,135.2,col,1.35,ls=ls)
        txt(x+8.7,135.2,s,7.5,col,True,'left')
    for j,visits in enumerate(([0,8,16],[0,8,12])):
        x0=23+j*90
        txt(x0-21,145.6,['Regular\n8-h grid','Maximin\nPPS'][j],7.95,[SLATE,TEAL][j],True,'left')
        t=np.linspace(0,20,501)
        for p,c,ls in [(24,TEAL,'-'),(6,ORANGE,(0,(2.7,1.6)))]:
            a.plot(x0+3.14*t,146.3-5.15*np.cos(2*np.pi*t/p),color=c,lw=1.25,ls=ls)
        for t0 in range(0,21,4):
            x=x0+3.14*t0
            txt(x,155.7,str(t0)+' h',7.25,INK if t0 in visits else SLATE,t0 in visits)
            if t0 in visits:
                line(x,140,x,152.7,SLATE,.62,zorder=0)
                yy=[146.3-5.15*np.cos(2*np.pi*t0/p) for p in (24,6)]
                if abs(yy[0]-yy[1])<1e-6:
                    dot(x,yy[0],1.03,'white',INK,1)
                else:
                    for u,c in zip(yy,[TEAL,ORANGE]):dot(x,u,1.07,c,'white',.4)
                    line(x,yy[0]+1.15,x,yy[1]-1.15,INK,1)
    txt(176,135.2,'Elapsed time',7.4,SLATE,h='right')
if __name__=='__main__':
    rows,_=scn(); summary=liver(); matched=align_harvests()
    neuron(rows); liver_panel(matched,summary); harmonics()
    f.savefig(OUT/'Figure-11.pdf',metadata={'Title':'PPS | Figure 11','CreationDate':None,'ModDate':None})
    if '--svg' in sys.argv: f.savefig(OUT/'Figure-11.svg',metadata={'Date':None})
