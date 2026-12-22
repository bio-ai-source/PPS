"""Estimate weights in one treated RPE1 filename block, score the plan on the other.

From reproduction/: python drug-robustness/prefix_allocation.py
The endpoint is model separation per allocated cell at an absolute rate difference of
60 degrees/hour, with a hypothetical 72-cell budget at 30, 80 and 90 minutes,
at least 16 per visit and zero angle tolerance. This is not an empirical power replay.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np


def evaluate(paper, output):
    sys.path.insert(0, str((paper / 'rpe1-biology').resolve()))
    from common import complex_matrix, load_groups, per_cell_information

    treated = load_groups()['drug']
    blocks = {
        prefix: sorted(i for i in treated if i.split('.')[0] == prefix)
        for prefix in ('0304', '0305')
    }
    assert tuple(map(len, blocks.values())) == (30, 43)
    assert set(blocks['0304']).isdisjoint(blocks['0305'])
    assert set(blocks['0304']) | set(blocks['0305']) == set(treated)

    counts = np.array([(a,b,72-a-b) for a in range(16,41)
                       for b in range(16,72-a-16+1)])
    assert len(counts) == 325
    equal = np.flatnonzero(np.all(counts == [24,24,24], axis=1))[0]
    relative_times = np.array([0.,50.,60.])/60
    phase = np.exp(2j*np.deg2rad(60)*relative_times)
    weights, scores = {}, {}
    for name, ids in blocks.items():
        z = complex_matrix([treated[i] for i in ids], 19)[:,[6,16,18]]
        weights[name] = per_cell_information(z)
        q = counts * weights[name]
        scores[name] = (q.sum(axis=1)-np.abs(q@phase))/(2*72)

    rows = []
    triples = lambda i: '/'.join(map(str,counts[i]))
    for train, test in [('0304','0305'),('0305','0304')]:
        training, held = scores[train], scores[test]
        train_ties = np.flatnonzero(np.isclose(training,training.max(),rtol=1e-12,atol=1e-12))
        test_ties = np.flatnonzero(np.isclose(held,held.max(),rtol=1e-12,atol=1e-12))
        for i in train_ties:  # All optimal schedules, with no tie-breaking by test-set outcomes.
            rows.append(dict(train_prefix=train,test_prefix=test,n_train=len(blocks[train]),
                n_test=len(blocks[test]),train_optimal=triples(i),n_train_optima=len(train_ties),
                test_equal_score=held[equal],test_selected_score=held[i],
                test_oracle_score=held.max(),test_oracle_all=';'.join(triples(j) for j in test_ties),
                gain_vs_equal_pct=100*(held[i]/held[equal]-1),
                efficiency_vs_test_oracle_pct=100*held[i]/held.max(),
                **{f'{role}_weight_{t}min':w for role,name in [('train',train),('test',test)]
                   for t,w in zip((30,80,90),weights[name])}))
    with output.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row['train_prefix'],'->',row['test_prefix'],row['train_optimal'],
              row['gain_vs_equal_pct'],row['efficiency_vs_test_oracle_pct'])

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument('--paper',type=Path,default=here.parent)
    parser.add_argument('--output',type=Path,default=here/'results'/'prefix_allocation.csv')
    opts = parser.parse_args()
    evaluate(opts.paper, opts.output)
