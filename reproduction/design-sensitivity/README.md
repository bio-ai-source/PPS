# Sensitivity of four-visit schedule rankings to planning relaxation rate

For each of 26 planning relaxation rates $\lambda \in \{0.35, 0.40, \ldots, 1.60\}$, we scored all 190 candidate four-visit schedules on the 24-tick lattice over $[0, 1]$ (minimum spacing two ticks, 1,600 cells per visit) across the remote-gap band $[\pi/2, 4\pi]$ under both maximin PPS (maximizing minimum remote KL divergence) and the normalized information-weighted spectral window (maximizing $1 - \max A$).

Retaining total angular information $q_+$ shifts the maximin-PPS interior ticks relative to the normalized weighted window even on this monotone-decay fixed-endpoint grid (at $\lambda = 0.50$ and $\lambda = 1.35$, shown below; Supplementary Note 5), foreshadowing the much larger divergences when collection endpoints are free or per-cell information varies steeply across harvests (Supplementary Notes 7–10).

| Planning relaxation rate | Maximin PPS interior ticks | Weighted-window interior ticks | Minimum KL for PPS (nats) | Minimum KL for weighted window (nats) |
| --- | --- | --- | ---: | ---: |
| 0.50 | 5, 15 | 8, 12 | 33.565 | 33.272 |
| 1.35 | 7, 10 | 8, 12 | 7.211 | 6.983 |

## Certified grid verification

`check_designs.py` certifies all 52 selected optima (26 relaxation rates $\times$ 2 rules) on a 4,097-point gap grid using analytic second-derivative enclosures of the squared spectral window; every winning lower bound strictly exceeds every competing upper bound in double precision.

```sh
python design-sensitivity/check_designs.py
```

| File under `results/` | Contents |
| --- | --- |
| `candidate-scores.csv` | Both scores, total angular information and worst gap across all 4,940 relaxation-rate and schedule combinations |
| `selected-schedules.csv` | Winning schedule under each criterion and planning relaxation rate |
| `design-grid-check.csv` | Certified lower bound for the winning score and largest upper bound among competing schedules |
