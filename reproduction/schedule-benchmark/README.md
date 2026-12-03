# Four-visit design comparison over a bounded rate domain

This self-contained analysis compares schedule selection rules before evaluating independent Gaussian snapshot draws. All rules face the same four visits, final observation time, set of possible interior times, and cell budget, varying the true signed rate over the whole domain rather than testing a single nominated alias.

## Design and evaluation

The initial and final visits are fixed at 0 and 1. The two interior visits lie on a lattice of 24 equal intervals, with separation of at least two ticks between consecutive visits. There are 190 feasible schedules, including equally spaced visits. The domain is [−2π, 2π] radians per unit time. The scalar variance is 1, initial anisotropy is 0.18, and the planning damping rate is 0.9. The design rules use no simulated test estimates or sampled rates. At visit k define the anisotropy rₖ = 0.18 exp(−2λtₖ), angular information qₖ = 4nrₖ²/(1−rₖ²) and normalized window A(h;w) = |Σwₖ exp(2ihtₖ)|/Σwₖ. The normalized window ignores the total magnitude of its weights.

| Rule | Schedule selection | Selected interior ticks out of 24 |
| --- | --- | --- |
| Equal visits | Uniform spacing | 8, 16 |
| Local information | Maximize the weighted centered sum of squared times with weights q | 15, 17 |
| Classical window | Minimize the largest A(h;1) on π/2 ≤ h ≤ 4π | 4, 16 |
| Classical mirror | The other maximizer of the classical score, related by time reversal | 8, 20 |
| Weighted window | Minimize the largest A(h;q) on the same remote-gap range | 8, 12 |
| Global κ | Maximize the minimum of Ψ(h)/h² over 0 ≤ h ≤ 4π using its continuous limit at zero | 2, 4 |
| Remote-gap PPS | Maximize minimum Gaussian KL = (Σqₖ)[1−max A(h;q)]/4 on the remote-gap range | 8, 12 |

The numerical search includes interval endpoints and refines all grid-local extrema detected at 2,049 equally spaced gaps. Schedule ties within relative tolerance 10⁻¹¹ and absolute tolerance 10⁻¹² are resolved lexicographically. Both optima of the classical window are evaluated. Varying the cell count equally at all visits scales the information without changing any rankings. The source candidate table gives each schedule's design scores at 1,600 cells per visit.

For each of nine combinations of true damping (0.35, 0.9, 1.6) and cells per visit (400, 1,600, 6,400), 5,000 independent trials draw the true rate uniformly on the domain and the phase uniformly on [0,π). Each trial uses exact Gaussian sample scatter matrices from a Bartlett decomposition under the true envelope at each visit. Independent random streams are used across settings. Within a setting the same rates, phases and base Gaussian/Wishart draws are used for all rules, permitting paired comparison.

All schedules use the same estimator with working damping fixed at 0.9, working initial anisotropy fixed at 0.18 and known population mean zero. For observed traceless moments zₖ = (S₁₁−S₂₂)/2 + iS₁₂, it maximizes |Σ zₖrₖ exp(−2iωtₖ)/(1−rₖ²)|. This profiles the unknown initial phase from the Gaussian working likelihood. The computation searches 1,025 rate grid points then interpolates the winning grid peak quadratically. Tied grid maxima favor the smaller rate. With equal spacing, a gap of 3π is an exact alias within the allowed domain. The main performance measure is the frequency of an absolute error of at least π/2. Mean squared error and median absolute error are reported separately. The primary measure, criteria and simulation grid are encoded in the script.

## Results

Under the planning damping and 1,600 cells per visit (6,400 total), the results were as follows. Each interval is a pointwise 95% Wilson interval for Monte Carlo frequency. MSE is in (radians per unit time)².

| Schedule rule | Remote errors / 5,000 | Percentage (95% interval) | MSE |
| --- | ---: | ---: | ---: |
| Equal visits | 1,298 | 25.96 (24.76–27.19) | 22.975 |
| Local information | 973 | 19.46 (18.39–20.58) | 8.708 |
| Classical window, earlier optimum | 22 | 0.44 (0.29–0.67) | 0.123 |
| Classical window, reflected optimum | 258 | 5.16 (4.58–5.81) | 4.322 |
| Weighted window | 16 | 0.32 (0.20–0.52) | 0.323 |
| Global κ | 147 | 2.94 (2.51–3.45) | 0.333 |
| Remote-gap PPS | 16 | 0.32 (0.20–0.52) | 0.323 |

Equal spacing gives a 25% lower bound on the probability of a large error for the uniform rate distribution used here. Every rate in [−2π,−π] has the same snapshot law as its partner 3π higher. Their intervals of estimates with error below π/2 are disjoint, so their two error probabilities sum to at least one. Integrating over this interval of length π and dividing by the full domain width 4π gives the bound at every cell count. At 6,400 cells per visit and damping 0.9, equal spacing gave 1,254 large errors in 5,000 trials (25.08%). The weighted-window and remote-gap rules gave zero in those trials.

The local-information optimum gives precise separation near the generating rate yet often selects a distant alternative. Two mirror-image schedules have the same unweighted window at every gap. Their error frequencies differ by over tenfold at the nominal setting because the true signal amplitude declines over time. Including the amplitude envelope distinguishes their information content. The weighted window and remote-gap PPS select the same schedule in this search. Relative to the earlier classical optimum, remote-gap PPS gives a difference of −0.12 percentage points (paired Monte Carlo SE 0.10 percentage points) but a higher squared error. At true damping 1.6 and 1,600 cells per visit, the two classical optima have 6.76% and 27.12% remote errors, compared with 10.08% for remote-gap PPS (difference from the earlier optimum +3.32 percentage points, paired SE 0.43). Damping misspecification affects both schedule design and the fixed-envelope estimator in this experiment. A schedule optimized for a worst-gap divergence need not minimize either average frequency of large errors or expected squared error.

The figure shows all nine conditions, combining the coincident model-weighted and remote-gap schedules and displaying both tied optima of the classical window. Error bars show pointwise 95% Wilson intervals across the 5,000 simulated trials per setting.

## Reproduction and data

From this directory run the following commands. No network access or other project modules are needed. The checked environment used Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8. The deterministic seed is 706139.

```sh
python benchmark.py
python check_results.py
```

`python benchmark.py --plot-only` redraws the figure from the saved tables without repeating the simulation. The figure text is typeset by XeLaTeX (`figstyle.apply_latex` in the paper directory), which needs a TeX installation with the `fontspec`, `lmodern`, `amsmath` and `pgf` packages.

| Path | Contents |
| --- | --- |
| results/candidate-scores.csv | All 190 candidate schedules and scores |
| results/selected-schedules.csv | Selected schedules and all scores |
| results/trials.csv.gz | One row per trial, with true rate and seven fitted rates |
| results/performance.csv | All 63 rule × damping × budget evaluations, binomial uncertainty and risk summaries |
| results/paired-comparisons.csv | Paired differences, Monte Carlo standard errors and both discordant counts against remote-gap PPS |
| results/schedule-comparison.pdf | Vector figure, with one panel per true damping |
| check_results.py | Reconstructs all 315,000 method-level decisions, 54 paired contrasts and their standard errors from the trials. Checks the profile formula against direct 2 × 2 Gaussian matrix likelihoods and the numerical maximizer against a 32,769-point reference grid on 100 independent inputs |
