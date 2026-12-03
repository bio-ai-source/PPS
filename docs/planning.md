# Plan an experiment with PPS

## Define the question

Choose two coordinates that have the same meaning and relative scale at every collection. Record time since a common origin. The tool models an **undirected covariance axis** rotating at a locally constant rate from an unknown starting angle. It profiles out that angle. With matching covariance spectra and independent Gaussian snapshots, PPS is twice the smallest KL divergence between the two rate laws. The paper treats a directed population mean separately in Supplementary Note 4 and in the circadian analyses. [Mean-direction implementation](../reproduction/model-extensions/mean_theory.py)

| Input | What to supply |
| --- | --- |
| Collection times | All in one unit, e.g. hours after synchronization. `2 h 35 min` is `31/12` hours in Python. |
| Rate domain | Plausible signed rates. Pass `--domain=-90,90 --deg` for −90 to +90° per time unit. Python accepts radians per time unit. |
| Rival gap | Absolute difference between two physically meaningful rates. For 15 and 0°/h the gap is 15°/h. The difference between +60 and −60°/h is 120°/h. |
| Cells | Independent cells collected at each visit. Use `--fractions 1,2,1` to assign 25%, 50%, 25% when sizing an experiment. |
| Pilot | Within-visit covariance eigenvalues in a common plane. Anisotropy is `(largest − smallest)/(largest + smallest)` and lies in [0,1). |

### Estimate a pilot profile

```sh
ppsdesign pilot --input examples/pilot-cells.csv --output pilot-profile.csv
```

Columns are `time,x,y`. The function groups cells by time and centres the two coordinates within each group. Each visit needs at least three cells spanning both dimensions to estimate a nonsingular covariance. That minimum is an input requirement. Use an independent pilot large enough to assess uncertainty in your system. A nearly circular cloud gives little angular information, even when its centre moves. A global change of feature scale can change the axis. Apply your intended transformation consistently before export.

The synthetic input gives anisotropies of about 0.600, 0.342 and 0.220 at 0, 3 and 6 h. You can also supply an empirical profile directly. The two required headers are `time,anisotropy`. Candidate times between pilot measurements use linear interpolation. Outside the measured range the interpolator holds the nearest endpoint value. Choose a window supported by your pilot or provide an explicit model for extrapolation. [Empirical RPE1 profile](../examples/rpe1-pilot-anisotropy.csv)

## Read a schedule check

```sh
ppsdesign check --times 0,3,6 --anisotropy 0.6 --cells 100 --domain=-90,90 --deg --band 30,130 --json
```

| Output | Interpretation and use |
| --- | --- |
| `exact_aliases` | All isolated positive half-turn gaps in the full domain width. At equal spacing they include 60, 120 and 180°/h. Change timing if a gap overlaps the rivals that matter. |
| `all_rate_gaps_aliased` | True when fewer than two distinct visits carry information. Every gap is then indistinguishable. |
| `smallest_kl_in_band`, `at_rate_difference` | Weakest sampled gap within the target band, after checking exact aliases between grid points. A positive grid minimum is a numerical planning diagnostic. Supplementary Note 12 provides interval-arithmetic certificates for its stated continuous-band example. |
| `local_rate_sd` | Local uncertainty scale from Fisher information. Small local uncertainty can coexist with distant aliases. |
| `cells_to_exclude_worst_rival` | Experiment-wide totals at the weakest evaluated gap, at the proposed allocation shares. The two entries are the Gaussian simple-pair planning approximation and the universal necessary bound within the model. |
| `predicted_large_error`, `zz_mse` | Valley-filled Ziv–Zakai planning values for uniform priors on the rate domain and starting phase. `predicted_mse` is the separate interval-error approximation. The `bayes_lower_bound_*` fields use the rigorous binary bound. MSE uses squared rate units. |

At an exact alias, the numerical infinite budget or local SD in a `check --json` report is serialized as `null`. The `cells` command labels an infinite total explicitly. Use `cells` to obtain both a total and per-visit counts. Under unequal allocation, the package rounds each requested share up and reports the sum of the resulting counts.

## Choose an objective

For a particular rival at 60°/h, rank visits by their targeted PPS. The same budget can be distributed unequally.

```sh
ppsdesign design --start 0 --stop 6 --step 0.5 --visits 3 --total-cells 72 --anisotropy-table examples/rpe1-pilot-anisotropy.csv --domain=-90,90 --deg --objective maximin --band 60,60 --allocation optimize --top 1
```

Use `large-error` to reduce the approximate probability of exceeding the specified error, `mse` to reduce the Ziv–Zakai mean-squared-error proxy, or `maximin` to maximize the weakest PPS across the rival band. The search enumerates candidate visit times. For `--allocation optimize` it numerically optimizes allocation shares and scores the integer allocations that fit the budget (default minimum share 10% per visit). `--fixed` sets mandatory lattice times, and `--min-gap` controls the shortest feasible separation. The default fixes the first and last lattice points.

For uncertain relaxation use `--epsilon 0.18 --damping 0.35,0.9,1.6` in place of a pilot table. Ranking then uses the worst regret ratio across models. The CLI's risk and KL summary fields describe the first supplied model. A certificate bounds how close a specified allocation comes to the best attainable allocation on the given times, at the specified rival.

```sh
ppsdesign certify --times 0.5,1.3333333333333333,1.5 --weights 32.26046489047341,24.86782364763247,27.60606113635546 --counts 34,0,38 --rival 60 --deg
```

The input weights here are **per-cell angular information**, `4*rho**2/(1-rho**2)`. The proposed score is 7.445444 PPS per allocated cell. The floating-point continuous upper bound is 7.445595. The outside-support bound applies to integer allocations that put at least one cell at an unused visit. The manuscript's two interval-arithmetic verifiers are included in the [allocation certificate directory](../reproduction/allocation-certificates).

## Python and downstream inference

```python
import numpy as np
import ppsdesign as pps

times = [0, 31 / 12, 6]
rho = [0.6] * 3
q = pps.angular_information([100] * 3, rho)
h = np.deg2rad(60)
psi = float(pps.separation(h, times, q))
kl_nats = float(pps.closest_kl(h, times, q))
total, counts = pps.cells_needed(times, rho, h, power=0.8, alpha=0.05)
assert np.isclose(psi, 2 * kl_nats)
assert (total, counts.tolist()) == (69, [23, 23, 23])
```

For an observed dataset, inspect the pilot's angle trajectories, curvature and between-acquisition variation. A cell-budget approximation describes a pair of model laws. To estimate the probability of retaining the reference and excluding **both** rival rates for your chosen procedure, use independent held-out cells and that procedure's confidence sets. The paper provides a runnable raw-cell Gaussian fit, calibrated profile-likelihood sets, and tolerance-aware replays. [Raw-cell fit and interval example](../reproduction/example_pps.py) · [Calibrated sets](../reproduction/achievability/README.md) · [Tolerance-aware replay](../reproduction/pilot-light/plr_tolerance.py)
