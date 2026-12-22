# Fixed-budget cell allocation and curvature transfer

This module implements the finite-budget endpoint forecasting, historical curvature correction and animal-held-out allocation benchmarks reported in Supplementary Note 11 and Supplementary Fig. 2.

Run from the `reproduction/` directory:

```bash
python extended-analyses/reproduce.py fixed-budget
```

## Protocol summary

* **Untreated RPE1 (150-cell budget)**: Leave-one-acquisition-out planning across all nine untreated acquisitions (30-min and mitosis window origins). Allocations span integer multiples of $N/15$ with at least $N/5$ per visit across 61 interior times, evaluated on 5,000 paired destructive track draws per acquisition. Historical nonlinear curvature transfer subtracts the unweighted mean training residual $b(t)$ while recomputing training tolerances identically across all comparators.
* **Mouse SCN (600-neuron primary budget)**: Evaluates all 220 three-collection schedules and 28 feasible allocations on the 3,038-neuron pilot with shared $3.68^\circ$ angular tolerance against the combined objective of reference retention, four-rival exclusion and $\pm4^\circ\,\mathrm{h}^{-1}$ whole-set confinement (1,000 paired held-out draws).
* **Mouse liver (300- and 600-cell budgets)**: Evaluates allocation optimization across all 36 training splits of one mouse per ZT (300 paired without-replacement draws per held-out animal tuple) for distant-rival exclusion ($0$ and $30^\circ\,\mathrm{h}^{-1}$).
