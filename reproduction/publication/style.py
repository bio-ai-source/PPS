"""Shared physical dimensions and type for the PPS manuscript figures."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
INK, TEAL, BLUE, ORANGE = '#142F41', '#00796F', '#3565A2', '#C65B2B'
GOLD, PURPLE, SLATE, GRID, MINT = '#D5982F', '#805797', '#617584', '#DBE4E8', '#E4F3EF'
# FUCCI state from normalized Geminin: G1 (red) to S-G2-M (green), centred on the
# operational G1-exit threshold of 0.30 (Supplementary Note 2).
FUCCI = mpl.colors.LinearSegmentedColormap.from_list('fucci', ['#C8433A', '#E9B44C', '#2E9E6B', '#1E7F55'])

def fucci(geminin):
    x = np.clip(np.asarray(geminin, float), 0, .9)
    return FUCCI(np.interp(x, [0, .3, .9], [0, 1/3, 1]))

def canvas(height_mm):
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans","Arial","DejaVu Sans"],
        "font.size": 8, "mathtext.fontset":"dejavusans", "axes.labelsize":8,
        "axes.titlesize":9.2, "axes.linewidth":0.65, "axes.labelpad":2.5,
        "axes.edgecolor":SLATE, "axes.labelcolor":INK, "axes.titlecolor":INK,
        "axes.spines.top":False, "axes.spines.right":False, "axes.axisbelow":True,
        "xtick.labelsize":7.5, "ytick.labelsize":7.5, "xtick.color":SLATE, "ytick.color":SLATE,
        "xtick.labelcolor":INK,"ytick.labelcolor":INK, "xtick.major.width":.6, "ytick.major.width":.6,
        "xtick.major.size":2.5, "ytick.major.size":2.5,"xtick.major.pad":2,"ytick.major.pad":2,
        "grid.color":GRID, "grid.linewidth":.5, "lines.linewidth":1.35, "lines.markersize":4,
        "text.color":INK,"legend.frameon":False,"legend.fontsize":7.5, "legend.handlelength":1.6,
        "figure.facecolor":"white", "pdf.fonttype":42, "ps.fonttype":42,"svg.fonttype":"none",
        "svg.hashsalt":"pps-figures","savefig.dpi":450,"savefig.bbox":None,
        "axes.prop_cycle": mpl.cycler(color=[TEAL,BLUE,ORANGE,PURPLE,SLATE,GOLD])
    })
    return plt.figure(figsize=(180/25.4,height_mm/25.4))

def axes(fig,x,y,w,h,**kwargs):
    H=fig.get_figheight()*25.4
    return fig.add_axes([x/180,1-(y+h)/H,w/180,h/H],**kwargs)

def panel(fig,x,y,letter,title):
    H=fig.get_figheight()*25.4
    fig.text(x/180,1-y/H,letter,weight='bold',fontsize=11,color=INK,va='center',ha='left')
    fig.text((x+6)/180,1-y/H,title,weight='bold',fontsize=9.2,color=INK,va='center',ha='left')

def save(fig,number):
    out=Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd()
    out.mkdir(parents=True,exist_ok=True)
    prefix='Supplementary-' if Path(sys.argv[0]).stem.startswith('supp') else ''
    name=f'{prefix}Figure-{int(number):02d}'
    fig.savefig(out/(name+'.pdf'),metadata={'Title':f'PPS | {prefix}Figure {int(number)}','CreationDate':None,'ModDate':None})
    if '--svg' in sys.argv[2:]:
        fig.savefig(out/(name+'.svg'),metadata={'Date':None})
    plt.close(fig)
