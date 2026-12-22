"""Optimize the minimum score ratio to equal allocation over two observed profiles.

Run prefix_allocation.py first to make prefix_allocation.csv. Execute this script
with its default paths, or pass --profiles and --output. Requirements: numpy, mpmath.
The interval check covers straight-line mixtures of the two estimated per-cell
information profiles. These mixtures are planning scenarios, not pooled-cell fits.
"""
import argparse
import csv
from fractions import Fraction
from pathlib import Path

import numpy as np
from mpmath import iv

iv.dps = 40
N = 72
EQUAL = (24,24,24)
FIXED = (32,16,24)
TIMES = (30,80,90)


def scores(weights, allocation, phase):
    q = allocation * weights
    return (q.sum(axis=-1)-np.abs(q@phase))/(2*N)


def interval_score(weights, counts, cosines, sines):
    q = [n*w for n,w in zip(counts,weights)]
    x, y = sum(v*c for v,c in zip(q,cosines)), sum(v*s for v,s in zip(q,sines))
    return (sum(q) - iv.sqrt(x**2+y**2))/(2*N)


def certify_mixtures(weights, selected, candidates, output):
    w0,w1=weights
    ps=[iv.mpf(0),5*iv.pi/9,2*iv.pi/3]
    cs,ss=[iv.cos(x) for x in ps],[iv.sin(x) for x in ps]
    calc=lambda w,n:interval_score(w,n,cs,ss)
    # For either endpoint the global minimum over the band cannot exceed its value.
    # Both endpoint comparisons use full outward-rounded interval scores.
    ratios=[[calc(w,n)/calc(w,EQUAL) for w in weights] for n in candidates]
    cap=iv.mpf('1.06991821')
    for n,ratio in zip(candidates,ratios):
        if tuple(n)!=tuple(selected):
            assert any(v<cap for v in ratio)
    winner_upper=iv.mpf('1.07045386')
    assert calc(w0,selected)/calc(w0,EQUAL)<winner_upper

    # Each per-cell separation is the minimum over a phase of a positive
    # weighted sum of sin^2, so varying the profile linearly is Lipschitz.
    r=iv.mpf('1.07045385')
    delta=[b-a for a,b in zip(w0,w1)]
    L=sum((int(n)+r*e)*abs(d) for n,e,d in zip(selected,EQUAL,delta))/N
    pending=[(Fraction(0),Fraction(1))]
    number=0
    while pending:
        a,b=pending.pop()
        m=(a+b)/2
        t=iv.mpf(m.numerator)/m.denominator
        d=(b-a)/2
        radius=iv.mpf(d.numerator)/d.denominator
        w=[x+t*dv for x,dv in zip(w0,delta)]
        if calc(w,selected)-r*calc(w,EQUAL)-L*radius>0:
            number+=1
        else:
            if b-a<Fraction(1,10**13):
                raise ArithmeticError('Interval width exhausted before certification')
            pending.extend([(a,m),(m,b)])
    output.write(f'All mixtures covered by {number} intervals.\n')
    output.write('Selected worst score ratio in (1.07045385,1.07045386).\n')
    output.write('Other 324 worst score ratios each below 1.06991821.\n')


def run(profiles,output,certificate):
    with profiles.open(newline='') as f:
        source={row['train_prefix']:row for row in csv.DictReader(f)}
    assert set(source)=={'0304','0305'}
    raw=[[source[prefix][f'train_weight_{t}min'] for t in TIMES] for prefix in sorted(source)]
    weights=np.array(raw,float)
    phase=np.exp(2j*np.deg2rad(60)*(np.asarray(TIMES)-30)/60)
    allocations=np.array([(a,b,N-a-b) for a in range(16,41) for b in range(16,N-a-16+1)])
    assert len(allocations)==325
    all_ratios=np.array([scores(w,allocations,phase)/scores(w,np.array(EQUAL),phase)
                         for w in weights])
    worst=all_ratios.min(axis=0)
    optimum=worst.max()
    tied=np.flatnonzero(np.isclose(worst,optimum,rtol=1e-12,atol=1e-12))
    assert len(tied)==1
    idx=tied[0]
    order=np.argsort(-worst)
    with output.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['n_30min','n_80min','n_90min','score_ratio_0304','score_ratio_0305',
                         'min_endpoint_ratio','worst_gain_pct'])
        for k in order:
            writer.writerow([*allocations[k],*all_ratios[:,k],worst[k],100*(worst[k]-1)])
    with certificate.open('w') as f:
        f.write(f'Profile numbers are the archived decimal weights in {profiles.name}.\n')
        f.write('Times 30, 80, 90 minutes; total 72 cells; minimum 16 per time.\n')
        f.write('Absolute rival gap 60 degrees/hour; angular tolerance zero.\n')
        f.write(f'Unique best endpoint allocation {allocations[idx].tolist()}.\n')
        certify_mixtures([[iv.mpf(v) for v in row] for row in raw],
                         tuple(map(int,allocations[idx])),
                         [tuple(map(int,row)) for row in allocations],f)


if __name__=='__main__':
    here=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profiles',type=Path,default=here/'results'/'prefix_allocation.csv')
    parser.add_argument('--output',type=Path,default=here/'results'/'robust_prefix_allocation.csv')
    parser.add_argument('--certificate',type=Path,default=here/'results'/'mixture_certificate.txt')
    args=parser.parse_args()
    run(args.profiles,args.output,args.certificate)
