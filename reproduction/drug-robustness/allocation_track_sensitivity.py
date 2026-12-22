"""Influence of each treated RPE1 track on the fixed-time target-allocation score.

Usage: python drug-robustness/allocation_track_sensitivity.py
Or:    python allocation_track_sensitivity.py --paper PATH_TO_PAPER --output OUTPUT.csv
Reads existing tracks and evaluates the same 325 integer allocations for each deletion.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np


def main(paper, output):
    sys.path.insert(0, str(paper.resolve() / "rpe1-biology"))
    from common import complex_matrix, load_groups, per_cell_information

    tracks = load_groups()["drug"]
    ids = sorted(tracks)
    times = np.array([0, 10, 12]) / 12
    z = complex_matrix([tracks[k] for k in ids], 19)[:, [6, 16, 18]]
    assert z.shape == (len(ids), 3) and len(ids) == 73
    allocations = np.array([(x, y, 72-x-y) for x in range(16,41)
                            for y in range(16,72-x-16+1)])
    assert len(allocations) == 325
    compared = [(24,24,24),(32,16,24)]
    equal, target = [np.flatnonzero(np.all(allocations == counts, axis=1))[0]
                     for counts in compared]
    phases = np.exp(2j * np.deg2rad(60) * times)
    rows = []
    # Return all numerical ties rather than silently selecting by iteration order.
    tolerance = 1e-12
    for i,track in enumerate(ids):
        angular_information = per_cell_information(np.delete(z,i,axis=0))
        weighted = allocations * angular_information
        scores = (weighted.sum(axis=1)-np.abs(weighted @ phases))/(2*72)
        best = np.argmax(scores)
        counts = allocations[best]
        ties = np.flatnonzero(np.isclose(scores, scores[best], atol=tolerance, rtol=tolerance))
        ties_text = ";".join("-".join(str(n) for n in allocations[j]) for j in ties)
        next_gap = scores[best] - max(scores[j] for j in range(len(scores)) if j not in ties)
        rows.append((track, *angular_information, scores[equal], scores[target],
                     scores[best], *counts, (scores[target]/scores[equal]-1)*100,
                     scores[target]/scores[best]*100, len(ties), ties_text,
                     target in ties, next_gap))
    header = ['omitted_track','info_30min','info_80min','info_90min','equal_score',
              'fixed_target_score','reoptimized_score','best_n_30min','best_n_80min',
              'best_n_90min','relative_gain_pct','relative_efficiency_pct','number_of_ties',
              'maximizing_allocations','fixed_target_is_maximizer','gap_to_next_distinct_score']
    with output.open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f);writer.writerow(header);writer.writerows(rows)
    gains=[r[10] for r in rows];efficiencies=[r[11] for r in rows]
    print('Positive score gains:',sum(g>0 for g in gains),'of',len(rows))
    print('Minimum, median and maximum gain (%):',*np.quantile(gains,[0,.5,1]))
    print('Minimum score as percentage of re-optimized score:',min(efficiencies))
    print('Deletions retaining the same maximizing allocation:',
          sum(r[14] for r in rows))
    print('Deletions with more than one maximizing allocation:',sum(r[12]>1 for r in rows))
    print('Smallest gap in per-cell score to next distinct allocation:', min(r[15] for r in rows))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    here=Path(__file__).resolve().parent
    parser.add_argument("--paper",type=Path,default=here.parent)
    parser.add_argument("--output",type=Path,default=here/"results"/"allocation-track-sensitivity.csv")
    args=parser.parse_args()
    main(args.paper,args.output)
