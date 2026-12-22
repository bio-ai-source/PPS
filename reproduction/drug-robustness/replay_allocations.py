"""Paired, fixed-time replay of the three 72-cell allocations in Supplementary Note 8.

Run with one BLAS thread: python drug-robustness/replay_allocations.py
All rules use the same tracks, rate reference, timing, estimand and pointwise grid.
The random uniforms for cell allocation and within-visit bootstraps are paired.
"""
from pathlib import Path
import csv

import numpy as np
import drug_robustness as dr
import plr_bootstrap as plr

FRAMES = (0, 10, 12)
COUNTS = ((24, 24, 24), (32, 16, 24), (30, 25, 17))
REPLAYS = 2000
SEED = 20261201
TIMES = np.asarray(FRAMES) / 12
HERE = Path(__file__).resolve().parent


def evaluate(z, order, uniforms, counts, ref):
    parts = np.split(order, np.cumsum(counts)[:-1], axis=1)
    values = [z[ids, dr.START+frame] for ids,frame in zip(parts,FRAMES)]
    angles, weights, boot_angles, boot_weights = [], [], [], []
    for i,(x,n) in enumerate(zip(values, counts)):
        a,q = plr.visit_stats(x)
        angles.append(a)
        weights.append(q)
        draw = (n*uniforms[:,:,i,:n]).astype(np.intp)
        sample = np.take_along_axis(x[:,None,:], draw, axis=2)
        a,q = plr.visit_stats(sample)
        boot_angles.append(a)
        boot_weights.append(q)
    theta,q = np.stack(angles,axis=-1),np.stack(weights,axis=-1)
    grid = plr.profile(theta,q,TIMES,plr.GRID)
    peaks = grid.max(axis=1)
    fitted = plr.GRID[grid.argmax(axis=1)]
    targets = np.deg2rad(ref + np.array([0.,-dr.RIVAL,dr.RIVAL]))
    statistics = 2*(peaks[:,None]-plr.profile(theta,q,TIMES,targets))
    theta_b,q_b = np.stack(boot_angles,axis=-1),np.stack(boot_weights,axis=-1)
    boot_peak = plr.profile(theta_b,q_b,TIMES,plr.GRID).max(axis=-1)
    coefficients = (q_b/4)*np.exp(2j*theta_b)
    boot_at_fit = np.abs(np.einsum("mbk,mk->mb",coefficients,np.exp(-2j*fitted[:,None]*TIMES)))
    rank = int(np.ceil(plr.LEVEL*(plr.B+1)))-1
    critical = np.partition(2*(boot_peak-boot_at_fit),rank,axis=1)[:,rank]
    accepted = statistics <= critical[:,None]
    kept = accepted[:,0]
    excludes = ~accepted[:,1:].any(axis=1)
    return np.column_stack((kept,excludes,kept & excludes))


def main():
    group = dr.load_groups()["drug"]
    z = dr.complex_matrix([group[i] for i in sorted(group)],dr.START+dr.SPAN+1)
    ref = dr.span_rate(z,FRAMES)
    assert len(z)==73 and all(sum(c)==72 for c in COUNTS)
    orders_rng,bootstrap_rng = map(np.random.default_rng,np.random.SeedSequence(SEED).spawn(2))
    orders = np.argsort(orders_rng.random((REPLAYS,len(z))),axis=1)[:,:72]
    result = [[] for _ in COUNTS]
    for start in range(0,REPLAYS,plr.CHUNK):
        selected = orders[start:start+plr.CHUNK]
        uniforms = bootstrap_rng.random((len(selected),plr.B,len(FRAMES),max(map(max,COUNTS))))
        for i,counts in enumerate(COUNTS):
            result[i].append(evaluate(z,selected,uniforms,counts,ref))
    raw = np.stack([np.concatenate(chunks) for chunks in result],axis=1)
    import gzip
    with gzip.open(HERE/'results/allocation-replay-events.csv.gz','wt',newline='') as out:
        writer=csv.writer(out);writer.writerow(['replay']+[f"{'-'.join(map(str,c))}_{event}" for c in COUNTS for event in ('kept','excluded','joint')])
        for i,r in enumerate(raw):writer.writerow([i+1,*r.ravel().astype(int)])
    with (HERE/'results/allocation-replays.csv').open('w',newline='') as out:
        writer=csv.writer(out);writer.writerow(['allocation','trials','reference_deg_h','kept','excluded_both','joint','only_this_success','only_equal_success','paired_joint_difference','mc_standard_error'])
        for i,c in enumerate(COUNTS):
            base,cur=raw[:,0,2],raw[:,i,2]
            paired=cur.astype(int)-base.astype(int)
            row=['-'.join(map(str,c)),REPLAYS,ref,*raw[:,i,:].mean(axis=0),int((cur & ~base).sum()),int((base & ~cur).sum()),paired.mean(),paired.std(ddof=1)/np.sqrt(REPLAYS)]
            writer.writerow(row);print(row,flush=True)

if __name__ == '__main__':
    main()
