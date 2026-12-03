# Matched-draw comparison of point estimators

This simulation measures whether the change in performance with collection times persists across three different point estimators, using the near-aliased and nonuniform three-visit schedules from Fig. 2 on common Gaussian draws.

## Results

Each schedule consists of 2,000 independent experiments. All estimators receive the same three observed scatter matrices within each experiment. Squared rate errors are in squared radians per squared time unit.

| Schedule | Method | Mean squared error (95% MC interval) | Absolute error at least π/2 (95% MC interval) |
|---|---|---:|---:|
| Near alias | APLS | 4.660 (4.443–4.877) | 47.30% (45.09–49.52%) |
| Near alias | Equal-weight phasor | 4.669 (4.452–4.885) | 47.45% (45.24–49.67%) |
| Near alias | Gaussian ML, known radial parameters | 4.665 (4.449–4.881) | 47.45% (45.24–49.67%) |
| Nonuniform | APLS | 0.01946 (0.01823–0.02069) | 0/2,000 (0–0.1843%) |
| Nonuniform | Equal-weight phasor | 0.02290 (0.02143–0.02436) | 0/2,000 (0–0.1843%) |
| Nonuniform | Gaussian ML, known radial parameters | 0.01915 (0.01795–0.02035) | 0/2,000 (0–0.1843%) |

At the two chosen generating rates the constant midpoint of the domain has squared error (3π/4)² = 5.55165 for every experiment.

For the nonuniform schedule, the paired mean difference in squared error (APLS minus equal-weight phasor) was −0.00343 (pointwise 95% MC interval −0.00439 to −0.00248). Against the known-radial likelihood estimator it was +0.000310 (+0.000058 to +0.000563). For the near-alias schedule the corresponding differences were −0.00867 (−0.05535 to +0.03801) and −0.00530 (−0.05190 to +0.04131). Changing the schedule led to the largest numerical change, including for the estimator supplied with the generating radial parameters.

## Protocol and inference

The rate domain is [−π,π]. In each experiment the rate takes one of −3π/4 and 3π/4 with equal probability, and the initial major-axis angle is 0.23 radians. The schedules are (0,1,1.01) and (0,0.29,0.73). Each has 8,000 cells at each time, zero mean known, isotropic variance a = 1, and anisotropy r_k = 0.20 exp(−2t_k). Exact Gaussian sample-scatter distributions are generated via a Bartlett factor in each time bin. Experiments are independent within and across schedules. APLS uses the implementation in pps.py. The three estimators optimize over the same 1,601-point grid; ties in each implemented objective are resolved by the first maximizing grid point. The constant midpoint comparator uses no data. Computation uses seed 913206 with separate NumPy streams per schedule.

Write Z_k = (M_11−M_22)/2 + i M_12 for each observed scatter matrix M. The equal-weight phasor estimator (the equal-weight periodogram of the article) maximizes the modulus of the sum of Z_k exp(−2ivt_k) over the grid of candidate rates v. Thus its weights on the *complex moments* are equal; the observed magnitudes still carry information. This is a complex first-harmonic fit. The known-radial likelihood estimator applies w_k = n_k r_k/(a²−r_k²) to the same sum. To derive it, substitute the analytic inverse covariance into the matrix Gaussian log likelihood. Apart from rate- and phase-independent terms, the log likelihood is the real part of

```
exp(−2ib) sum_k w_k Z_k exp(−2ivt_k).
```

Maximization over b yields the weighted modulus. At the true model, maximize the *expected* log likelihood over b and subtract this from its value at the generating rate and phase. The loss is (q_+ − |sum_k q_k exp(2iht_k)|)/4 = Ψ(h)/2. This order of expectation and maximization describes separation between distributions. Computing the maximum on each sample describes estimation. The script checks the non-profiled score expression against full covariance-matrix Gaussian log likelihood differences.

Monte Carlo intervals for mean loss and paired mean differences use the empirical standard error over the 2,000 independent draws and the two-sided normal multiplier 1.96. Contrasts use the within-draw difference in squared error. For individual large-error fractions the script reports exact two-sided Clopper–Pearson intervals. All intervals are pointwise. The first 100 draws of each schedule were also recomputed at 3,201 grid points. The largest rate change observed in this check was 0.001964, half of one coarse step.

The chosen two rates and two schedules define this simulation. Radial parameters are given only to the likelihood oracle, and the fixed phase is justified by rotation invariance under this model. The event |error|≥π/2 is a large-error diagnostic on an unwrapped rate interval, distinct from a confidence set retaining the generating value while excluding a designated rival.

## Reproduction

From the directory containing pps.py and validate_pps.py execute the command below. The supplied CSVs were generated with Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8; consult the package environment for supported dependencies.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python estimator-benchmark/compare_estimators.py --output check/estimators
```

The script outputs replicates.csv with each generating rate and four estimates, estimator-summary.csv with per-method errors, paired-contrasts.csv with within-experiment differences relative to APLS, and grid-check.csv with the resolution check. All four files from the reported run are included under results/.
