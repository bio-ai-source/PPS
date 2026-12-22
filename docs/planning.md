# Plan an experiment with PPS

## Define the question

Choose two coordinates that share a consistent biological meaning and relative scale across collections, and record time since a common origin. `ppsdesign` models two cyclic readout geometries:

* **Undirected covariance axis (`--readout axial`, default, $180^\circ$ periodicity)**: appropriate when the principal axis of an elongated cell cloud tracks progression (for example, FUCCI cell-cycle reporters or S–G2/M gene PCA coordinates) and per-visit additive batch shifts should be removed by centring.
* **Directed population mean (`--readout directed`, $360^\circ$ periodicity)**: appropriate when a population centroid revolves around a consistent origin (for example, circadian clock-gene planes in SCN neurons or hepatocytes).

For independent Gaussian snapshots, PPS equals twice the closest Kullback–Leibler (KL) divergence after profiling out the starting phase for covariance axes with matching spectra or rotating means with matched radii and isotropic variance.

| Input | What to supply |
| --- | --- |
| Readout geometry | `--readout axial` (180°, default) or `--readout directed` (360°). |
| Collection times | All in one unit (for example, hours after synchronization; `2 h 35 min` is `31/12` hours in Python). |
| Rate domain | Plausible signed rates. Pass `--domain=-90,90 --deg` for −90 to +90° per time unit (Python API uses radians unless noted). |
| Rival gap | Absolute difference between two competing rates (for example, 60°/h for the half-turn alias of 3-h axial spacing, or 15°/h for 24-h directed circadian spacing). |
| Cells | Independent cells collected at each visit. Use `--fractions 1,2,1` to specify unequal allocation shares when sizing a design. |
| Pilot precision | **Axial**: eigengap-to-trace anisotropy $\rho_k = (\ell_1 - \ell_2)/(\ell_1 + \ell_2) \in [0, 1)$, via `--anisotropy` or `--anisotropy-table`. **Directed (or custom weights)**: per-cell precision $w_k = 4\lvert m_k\rvert^2/v_{\perp,k} \ge 0$, via `--weights` or `--weights-table`. |

## Estimate a pilot profile

```sh
# Undirected covariance axis (writes time, anisotropy, n_pilot)
ppsdesign pilot --input examples/pilot-cells.csv --output pilot-profile.csv

# Directed population mean (writes time, weight, n_pilot; optional --origin x,y)
ppsdesign pilot --readout directed --input your-circadian-cells.csv --output circadian-weights.csv
```

Input columns are `time,x,y` (one row per independent pilot cell, at least three cells per collection time). For `--readout axial`, coordinates are centred separately within each visit and eigengap-to-trace anisotropy is returned. For `--readout directed`, the origin defaults to the unweighted average of visit centroids (or pass `--origin x,y`) and per-cell directional precision $4\lvert m_k\rvert^2/v_{\perp,k}$ is returned. Alternatively, supply a precomputed two-column `time,anisotropy` CSV ([examples/rpe1-pilot-anisotropy.csv](../examples/rpe1-pilot-anisotropy.csv)) or `time,weight` CSV ([examples/scn-pilot-weights.csv](../examples/scn-pilot-weights.csv)) directly to `ppsdesign design`.

The directed pilot command uses the unbiased tangential sample variance with divisor $n_k-1$. To reconstruct the SCN design weights from the archived pilot coordinates, multiply each returned weight by $n_k/(n_k-1)$ to use the empirical variance with divisor $n_k$. The example SCN table already contains the design weights.

## Audit a candidate schedule

```sh
# Axial (180°) example
ppsdesign check --times 0,3,6 --anisotropy 0.6 --cells 100 \
    --domain=-90,90 --band 30,130 --deg --json

# Directed (360°) circadian example
ppsdesign check --readout directed --times 14,42,54 --weights 0.573,0.326,0.717 \
    --cells 200 --domain=-7.5,37.5 --band 2,22.6 --deg --json
```

| Output | Interpretation |
| --- | --- |
| `exact_aliases` | All isolated positive alias gaps across the domain width (at 0, 3, 6 h axial: 60, 120 and 180°/h; at 0, 24, 48 h directed: 15, 30 and 45°/h). |
| `all_rate_gaps_aliased` | True when fewer than two distinct visits carry angular information. |
| `smallest_kl_in_band`, `at_rate_difference` | Weakest sampled gap across the guarded band after checking exact aliases between grid points. Supplementary Notes 3, 5, 8 and 10 provide interval-arithmetic certificates for the manuscript band designs. |
| `local_rate_sd` | Local uncertainty scale from phase-profiled Fisher information $I_e$ (note that small local uncertainty can coexist with distant aliases). |
| `cells_to_exclude_worst_rival` | Experiment-wide total cells at the weakest band gap: Gaussian closest-pair approximation, Theorem 2 total-variation lower bound, and matched-spectrum reflection lower bound. |
| `predicted_large_error`, `zz_mse` | Valley-filled Ziv–Zakai planning values under uniform priors; `bayes_lower_bound_*` report the rigorous Proposition 1 bounds. |

## Size an experiment

```sh
# Axial cell-cycle sizing
ppsdesign cells --times 0,2.5833333333333335,6 --anisotropy 0.6 \
    --rival 60 --power 0.8 --alpha 0.05 --deg --json

# Directed circadian sizing using per-cell directional weights
ppsdesign cells --readout directed --times 14,42,54 --weights 0.573,0.326,0.717 \
    --rival 15 --power 0.8 --alpha 0.05 --deg --json
```

The `most_powerful_test` field is the Gaussian closest-pair approximation (pass `--inflation` to scale by an empirical procedure factor). The lower bounds apply to the specified timing and allocation proportions (`--fractions`) under the matched-spectrum Gaussian model. The sizing routine rounds each proposed visit count up separately. For exact aliases, `check --json` returns `null` for infinite budgets and `cells` prints `"infinite (exact alias)"`.

## Optimize visit times, cell allocations and certificates

```sh
# Axial schedule with joint count optimization
ppsdesign design --start 0 --stop 6 --step 0.5 --visits 3 --total-cells 72 \
    --anisotropy-table examples/rpe1-pilot-anisotropy.csv --domain=-90,90 --deg \
    --objective maximin --band 60,60 --allocation optimize --top 1

# Directed circadian search across all 220 triples on CT14–58 (free endpoints)
ppsdesign design --readout directed --start 14 --stop 58 --step 4 --visits 3 \
    --fixed none --total-cells 600 --weights-table examples/scn-pilot-weights.csv \
    --domain=-7.5,37.5 --band 2,22.6 --deg --objective maximin --top 3
```

By default, the first and last grid times are fixed; pass `--fixed t1,t2` to specify required visits or `--fixed none` to leave all visits free. Tabulated pilot profiles use linear interpolation and hold endpoint values constant outside the sampled range. `--allocation optimize` searches over continuous allocations and rounds counts to the requested integer total.

Supported objectives are `large-error` and `mse` (valley-filled Ziv–Zakai risk proxies, PPS-risk) and `maximin` (maximin PPS). Supplying `--epsilon 0.18 --damping 0.35,0.9,1.6` selects minimax-regret schedules robust across uncertain relaxation rates; the reported regret covers all supplied rates while other diagnostics use the first rate (`summary_damping`). For `--objective mse`, schedules are ranked by `zz_mse`, while `predicted_mse` reports the union-bound approximation.

To certify an allocation against a specified rival gap (Supplementary Notes 3 and 8; pass `--readout directed` for $360^\circ$ readouts):

```sh
ppsdesign certify --times 0.5,1.3333333333333333,1.5 \
    --weights 32.26046489047341,24.86782364763247,27.60606113635546 \
    --counts 34,0,38 --rival 60 --deg
```

Here `--weights` supplies per-cell angular ($4\rho^2/(1-\rho^2)$) or directional ($4|m|^2/v_\perp$) information. Executable interval-arithmetic verifiers for the manuscript allocations are in [reproduction/allocation-certificates/](../reproduction/allocation-certificates/).

## Python API and finite-budget forecasting

```python
import numpy as np
import ppsdesign as pps

# Axial (180°) design and sizing
times = [0, 31 / 12, 6]
rho = [0.6] * 3
q = pps.angular_information([100] * 3, rho)
h = np.deg2rad(60)
psi = float(pps.separation(h, times, q))
kl_nats = float(pps.closest_kl(h, times, q))
total, counts = pps.cells_needed(times, rho, h, power=0.8, alpha=0.05)
assert np.isclose(psi, 2 * kl_nats)
assert (total, counts.tolist()) == (69, [23, 23, 23])

# Directed (360°) circadian search from per-cell weights
model = pps.table_weights([14, 18, 34, 42, 54], [0.57, 0.71, 1.25, 0.33, 0.72])
cands = pps.lattice_schedules(14, 54, 4, 3, fixed=())
best, = pps.search(cands, 600, model, np.deg2rad(45), objective="maximin",
                   band=(np.deg2rad(2), np.deg2rad(22.6)),
                   readout="directed", per_cell_weights=True, top=1)
```

For finite-budget joint endpoint forecasting with curvature allowances and whole-set confinement (Supplementary Note 11), `ppsdesign` exposes `pilot_arc_draws`, `forecast_joint_success` and `geometry_scores` (supporting both `period=180` for axes and `period=360` for directed means; see worked scripts in [reproduction/extended-analyses/fixed-budget/](../reproduction/extended-analyses/fixed-budget/)). Downstream calibrated profile-likelihood sets and tolerance-aware replays are provided in [reproduction/achievability/](../reproduction/achievability/) and [reproduction/pilot-light/](../reproduction/pilot-light/).

For example, the following three-visit forecast uses synthetic directed means, per-cell covariance matrices and a 5° curvature allowance. For `geometry_scores`, the per-cell PPS weights are `4 * arcs.information` for both directed means and second-moment axes. Use gaps in degrees with periods of 180° and 360° or in radians with periods of $\pi$ and $2\pi$, respectively for axes and directions. Its three outputs are the minimum named-gap PPS, one minus the largest normalized window modulus, and the local Fisher information for a rate in radians per time unit.

```python
import numpy as np
import ppsdesign as pps

times = np.array([14., 42., 54.])
visits = np.array([[0, 1, 2]])
counts = np.array([[200, 200, 200]])
means = np.exp(1j * np.deg2rad(15 * times))
arcs = pps.pilot_arc_draws(means, np.tile(np.eye(2), (3, 1, 1)),
                           counts=[200], draws=1024, seed=42)
success = pps.forecast_joint_success(arcs, times, visits, counts, 15., [0., 30.],
                                     period=360., tolerance=5.,
                                     domain=(-7.5, 37.5), confinement=(11., 19.))
score, window_loss, local = pps.geometry_scores(
    times, visits, counts, 4 * arcs.information, gaps=[15.], period=360.)
```

Pass `method="reflection"` to `ppsdesign.psi_needed` or `ppsdesign.cells_needed` to compute the sharper matched-spectrum reflection bound of Theorem 2 directly in Python (also reported automatically by `ppsdesign cells` and `ppsdesign check`, and certified via interval arithmetic in [verify_reflection_bound.py](../reproduction/verify_reflection_bound.py)).
