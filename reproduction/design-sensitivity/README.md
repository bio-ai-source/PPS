# Sensitivity of four-visit schedules to the assumed decay

An error in a four-visit experiment can arise from the times selected before acquisition or the likelihood weights used for analysis. In the four-visit benchmark, the baseline evaluation uses damping 0.9 for both. This sensitivity analysis varies those two decisions independently while holding the generating experiment, cell budget, candidate schedules, estimator grid and definition of a large error fixed.

## Selecting times

For each of 26 planning dampings from 0.35 to 1.60 in steps of 0.05, we scored every one of the 190 candidate schedules on the remote-gap band from π/2 to 4π. Times are given as integer ticks out of 24, with endpoints fixed at 0 and 24. Each visit uses 1,600 cells. The information-weighted window maximizes the deficit 1 − max A, and targeted PPS maximizes the minimum remote KL divergence, equal to the deficit multiplied by total angular information divided by four. Total information varies with the times under a decaying envelope.

The two rules chose the same schedule at 24 of 26 planning values, including all three used to generate observations. The two differences illustrate the effect of retaining absolute information in the design score.

| Planning damping | PPS interior ticks | Weighted-window interior ticks | Minimum KL for PPS (nats) | Minimum KL for weighted window (nats) |
|---|---|---|---:|---:|
| 0.50 | 5, 15 | 8, 12 | 33.565 | 33.272 |
| 1.35 | 7, 10 | 8, 12 | 7.211 | 6.983 |

The initial design search uses the 2,049-gap grid and scalar peak refinement. An independent calculation checks all 52 reported winners (26 dampings and two rules) using 4,097 gap values including the endpoints. For normalized weights p, the second derivative of the squared window is bounded in magnitude by eight times the weighted variance of the visit times. Linear interpolation thus bounds the continuous squared-window maximum from above by the largest grid value plus Varₚ(t) times the squared grid spacing. The largest grid value is also a lower bound on the continuous maximum. After transformation to each design score, each winner's lower bound exceeded every other schedule's upper bound in double precision. These analytical enclosures account for gaps between grid points.

## Separating the planning and fitting assumptions

We generated 5,000 trials at each of the three true dampings, using the shared random streams for 1,600 cells per visit. The generative distributions, common-random-number coupling across designs, range of rates, and likelihood search are described in the schedule benchmark. The same observed moments were reused when only the fitted damping changed. For analysis of the strongest damping, the table gives a large error when the absolute rate error was at least π/2.

| Design for true damping 1.6 | Fitted damping | Large errors / 5,000 | Frequency | Mean squared error |
|---|---:|---:|---:|---:|
| Targeted PPS planned at 0.9 (8, 12) | 0.9 | 504 | 10.08% | 7.154 |
| Targeted PPS planned at 0.9 (8, 12) | 1.6 | 471 | 9.42% | 7.018 |
| Targeted PPS planned at 1.6 (7, 10) | 0.9 | 236 | 4.72% | 3.518 |
| Targeted PPS planned at 1.6 (7, 10) | 1.6 | 204 | 4.08% | 3.480 |
| Earlier classical window (4, 16) | 1.6 | 214 | 4.28% | 0.540 |
| Reflected classical window (8, 20) | 1.6 | 1,284 | 25.68% | 19.732 |

Holding the likelihood at 0.9, replanning reduced the large-error frequency by 5.36 percentage points (paired Monte Carlo standard error 0.35 percentage points). On the damping-0.9 schedule, using the true likelihood weights reduced it by 0.66 percentage points (paired standard error 0.20). With calibrated planning and fitting, PPS minus the earlier classical window was −0.20 percentage points (paired standard error 0.34). Rankings also depend on the evaluation loss: minimum pairwise KL optimizes a worst-gap divergence, whereas average squared error and large-error frequency also depend on the positions of competing branches. `results/performance.csv` lists every evaluated schedule and fitting choice.

These calculations share the benchmark trials and evaluate schedules across the 24-tick lattice.

## Reproduction

From this directory, using the parent paper's requirements, run the following commands.

```sh
python sensitivity.py
python check_designs.py
python check_results.py
```

The script imports the neighboring schedule benchmark and cross-checks every overlapping nominal large-error count and mean squared error against the benchmark CSV. The result checker reconstructs event rates, squared errors, discordances and paired standard errors from 225,000 fits on 15,000 generating trials. The rows of the trial file share experiments across fitting choices. Individual fits are dependent within a trial.

| File under results/ | Contents |
|---|---|
| candidate-scores.csv | Both scores, the total angular information and the worst gap for all 4,940 planning-damping and schedule combinations |
| selected-schedules.csv | Best placements under each rule and planning damping |
| design-grid-check.csv | Lower bound for the winning score and largest upper bound among all other schedules |
| performance.csv | Event counts, pointwise Wilson intervals and mean squared error by true damping, schedule and fitted damping |
| paired-contrasts.csv | Event-rate differences and Monte Carlo standard errors in proportions with discordant counts |
| trials.csv.gz | Long-form per-trial fitted rates for every evaluated design and fit |
