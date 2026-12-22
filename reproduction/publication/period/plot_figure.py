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
SLATE,GRID,MINT='#617584','#DBE4E8','#E4F3EF'
W,H=180,165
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
    txt(56,10,'Harvest time (CT)',7.5,SLATE,True)
    txt(101,10,'Localized',7.5,SLATE,True)
    txt(132.1,10,'Localized + 30 h',7.5,ORANGE,True)
    txt(166.3,10,'Joint success',7.5,TEAL,True)
    def axis(t): return 35.6+(t-14)*1.16
    for i,r in enumerate((rows[2],rows[0],rows[1])):
        y=16.5+8.35*i
        if i==2: box(1,y-4,178,8,MINT)
        col=[SLATE,BLUE,TEAL][i]
        txt(2,y,['Best regular','Band PPS','PPS forecast'][i],8.1,col,True,'left')
        line(axis(14),y,axis(58),y,'#AABAC4',.7)
        for ct in range(14,59,4):
            if str(ct) in r['ct'].split('-'):
                dot(axis(ct),y,2.55,col,'white',.5)
                txt(axis(ct),y,str(ct),7.25,'white',True)
            else: dot(axis(ct),y,.49,'#AABAC4')
        good=r['localized_excluding_30h']; rem=r['localized_compatible_30h']
        loc=good+rem; n=r['replays']
        txt(101,y,f'{100*loc/n:.1f}%',8.9,INK,True)
        txt(116.4,y,'−',9.3,SLATE)
        txt(132.1,y,f'{100*rem/n:.1f}%',8.9,ORANGE,True)
        txt(148.8,y,'=',9.3,SLATE)
        txt(166.3,y,f'{100*good/n:.1f}%',10.3,TEAL,True)
    line(1.3,39.2,178.7,39.2,'#BBCBD2')
def clock(x,y,r,g,c):
    times=[0,*np.cumsum([int(v) for v in g.split('-')])[:2]]
    a.add_patch(Circle((x,y),r,fc='white',ec='#AABBC4',lw=.72,zorder=1))
    t=np.arange(6)*np.pi/3
    ps=np.c_[x+r*np.sin(t),y-r*np.cos(t)]
    a.add_patch(Polygon(ps[np.array(times)//4],closed=True,ec=c,lw=1,fc=mpl.colors.to_rgba(c,.12),zorder=2))
    for j,(xx,yy) in enumerate(ps):
        dot(xx,yy,.85 if 4*j in times else .55,c if 4*j in times else 'white',c if 4*j in times else SLATE)
def liver_panel(rows,summary):
    txt(1.6,44.3,'Liver harvests',9.2,INK,True,'left')
    header(62,44.3,'b','10x nuclei')
    header(121.8,44.3,'c','Parse whole cells')
    txt(117.8,44.5,'GSE288579',7.25,SLATE,h='right')
    txt(178,44.5,'GSE292219',7.25,SLATE,h='right')
    txt(1.7,50.2,'Gaps (h)',7.4,SLATE,True,'left')
    txt(1.7,54.4,'ZT in b',7.2,SLATE,h='left')
    txt(1.7,58.4,'ZT in c',7.2,SLATE,h='left')
    def X(i):return 23.3+6.3*i
    for i in range(6):
        txt(X(i),54.4,str(i*4+2),7.35)
        txt(X(i),58.4,str(i*4+3),7.35)
    dot(22.8,49.6,.91,INK);txt(25.1,49.6,'Fit',7.2,h='left')
    dot(34.1,49.6,.87,'white',SLATE);txt(36.3,49.6,'Withheld',7.2,h='left')
    h=3.24
    def y(k):return 63.7+h*k+1.55*(k>=12)+1.55*(k>=18)
    for j,s in enumerate(STUDIES):
        x0=63+59*j
        def Xv(v):return x0+(v+4)*3.48
        txt(x0+17.4,50.2,'log₂ (rival MSE / daily MSE)',7.45,SLATE,True)
        txt(x0+45.8,53.9,'Daily best\non both',7.5,INK,True)
        for v in (-4,-2,0,2,4,6):
            x=Xv(v)
            txt(x,58,str(v).replace('-','−'),7.15,SLATE)
            line(x,60.6,x,y(19)+1.8,'#9AAEB9' if v==0 else GRID,.75 if v==0 else .4,zorder=1)
        for k,r in enumerate(rows):
            yy=y(k)
            v1=r[s+'_train_log2_ratio']; v2=r[s+'_test_log2_ratio']
            line(Xv(v1),yy-.44,Xv(v2),yy+.44,'#A3B5BD',.68,zorder=2)
            a.plot(Xv(v1),yy-.44,marker='D',color=BLUE,ms=3.65,markeredgecolor='white',markeredgewidth=.35,zorder=4)
            dot(Xv(v2),yy+.44,.8,TEAL,'white',.38,5)
            if r[s+'_joint']:
                a.plot(x0+38,yy,marker='s',color=TEAL,ms=4.0,markeredgewidth=0,zorder=5)
        for g,start,end in zip(GROUPS,[0,12,18],[11,17,19]):
            mid=(y(start)+y(end))/2
            q=next(v for v in summary if v['study']==s and v['gaps_h']==g)
            txt(x0+47,mid-(2.0 if start!=18 else 0),f"{q['both']}/{q['triples']}",9.1,TEAL if start==0 else INK,True)
            if start!=18:
                txt(x0+47,mid+2.15,f"{100*q['both']/q['triples']:.1f}%",7.2,SLATE)
    for i,r in enumerate(rows):
        yy=y(i); pos=[int(t) for t in r['positions'].split('-')]
        if r['joint_in_both_studies']:
            box(19.5,yy-h*.45,84.0,h*.9,'#DFF2EB')
            box(120.2,yy-h*.45,42.3,h*.9,'#DFF2EB')
        for j in range(6):
            selected=j+1 in pos
            dot(X(j),yy,.92 if selected else .72,INK if selected else 'white',INK if selected else '#92A8B2',.48)
    for i in (12,18):
        line(1.5,y(i)-h/2-.77,178.5,y(i)-h/2-.77,'#BDCDD3')
    for j,(g,k,end) in enumerate(zip(GROUPS,[0,12,18],[11,17,19])):
        mid=(y(k)+y(end))*.5
        if j<2:
            clock(10,mid-2.8,5.75,g,[TEAL,SLATE][j])
            txt(10,mid+5.5,g.replace('-',', '),7.35,[TEAL,INK][j],True)
        else:
            clock(4.9,mid,2.43,g,SLATE)
            txt(13.97,mid,'8, 8, 8',7.35,INK,True)
        if j==0:txt(10,mid+10,'Maximin\nPPS',7.35,TEAL,True)
    y0=132.6
    a.plot(3.1,y0,'D',ms=4,mew=0,color=BLUE)
    txt(5.8,y0,'Fit',7.4,h='left')
    dot(15,y0,.93,TEAL)
    txt(17.6,y0,'Prediction',7.4,h='left')
    a.plot(35.5,y0,'s',ms=4.3,mew=0,color=TEAL)
    txt(38,y0,'Both favour 24 h',7.4,h='left')
    box(62.7,y0-1.3,4.2,2.6,'#C2E9DD')
    txt(68.3,y0,'Both in each cohort',7.4,h='left')
    txt(178,y0,'Positive values favour the 24-h model',7.4,SLATE,h='right')
    line(1.3,136.4,178.7,136.4,'#BBCBD2')
def harmonics():
    header(1.3,140.6,'d','A 4-h shift separates daily and 6-h waves')
    for x,col,s,ls in [(114,TEAL,'24 h','-'),(135,ORANGE,'6 h',(0,(2.7,1.6)))]:
        line(x,140.6,x+6.7,140.6,col,1.35,ls=ls)
        txt(x+8.7,140.6,s,7.5,col,True,'left')
    for j,visits in enumerate(([0,8,16],[0,8,12])):
        x0=23+j*90
        txt(x0-21,151,['Regular\n8-h grid','Maximin\nPPS'][j],7.95,[SLATE,TEAL][j],True,'left')
        t=np.linspace(0,20,501)
        for p,c,ls in [(24,TEAL,'-'),(6,ORANGE,(0,(2.7,1.6)))]:
            a.plot(x0+3.14*t,151.7-5.15*np.cos(2*np.pi*t/p),color=c,lw=1.25,ls=ls)
        for t0 in range(0,21,4):
            x=x0+3.14*t0
            txt(x,161.1,str(t0)+' h',7.25,INK if t0 in visits else SLATE,t0 in visits)
            if t0 in visits:
                line(x,145.4,x,158.1,SLATE,.62,zorder=0)
                yy=[151.7-5.15*np.cos(2*np.pi*t0/p) for p in (24,6)]
                if abs(yy[0]-yy[1])<1e-6:
                    dot(x,yy[0],1.03,'white',INK,1)
                else:
                    for u,c in zip(yy,[TEAL,ORANGE]):dot(x,u,1.07,c,'white',.4)
                    line(x,yy[0]+1.15,x,yy[1]-1.15,INK,1)
    txt(176,140.6,'Elapsed time',7.4,SLATE,h='right')
if __name__=='__main__':
    rows,_=scn(); summary=liver(); matched=align_harvests()
    neuron(rows); liver_panel(matched,summary); harmonics()
    f.savefig(OUT/'Figure-11.pdf',metadata={'Title':'PPS | Figure 11','CreationDate':None,'ModDate':None})
    if '--svg' in sys.argv: f.savefig(OUT/'Figure-11.svg',metadata={'Date':None})
