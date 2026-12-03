"""Bootstrap-calibrated profile-likelihood rate sets for the palbociclib-treated cohort.

    python drug-robustness/plr_bootstrap.py        # about 15 minutes

The per-visit arcs of drug_robustness.py are projected onto the rate with a Bonferroni split
across visits, the most conservative construction compared in main-text Fig. 3 (branch-complete
projection). Here every design is analysed instead with the profile-likelihood statistic of
main-text Methods,
    T(v) = 2 { max_u |X(u)| - |X(v)| },   X(u) = sum_k w_k exp(2 i theta_k) exp(-2 i u t_k),
with visit axis estimates theta_k and weights w_k = q_k / 4, where q_k is the sandwich angular
information of the n cells of visit k (robust to radial kurtosis: it uses only the angular
component of the second moment). Because the treated clouds are heavy-tailed, the critical value
is not taken from the Gaussian pivot but calibrated in every replay by a nonparametric bootstrap
that resamples cells within visits: c* is the ceil(0.95 (B + 1))-th smallest of T*(v_hat) over
B = 199 resamples, with v_hat the replay's own estimate. The set is {v : T(v) <= c*}.

Rules (fixed before evaluation, identical for every design): rate grid -90 to 90 deg/h in steps
of 0.25 for the maximum; T evaluated exactly at the dense reference rate and at the two aliases
+-60 deg/h; destructive draws of 3n distinct tracks from all 73 tracks (2,000 replays per budget);
designs and dense references as in drug_robustness.py (power_curves) and twins.py.

Output: drug-robustness/results/plr-bootstrap.csv
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import drug_robustness as dr  # noqa: E402

B = 199
LEVEL = 0.95
GRID = np.deg2rad(np.arange(-90.0, 90.0 + 1e-9, 0.25))
SEED = dr.SEED + 23
BUDGETS = (6, 8, 12, 16, 20, 24)
TRIALS = 2000
CHUNK = 40
TWINS = {"Unweighted window, tied twin": (0, 18, 27), "Unweighted window, mirrored": (45, 63, 72)}


def visit_stats(values):
    """Axis angle (rad) and sandwich angular information of n cells; values (..., n) complex."""
    c = values - values.mean(axis=-1, keepdims=True)
    sq = c**2
    m = sq.mean(axis=-1)
    orth = np.imag(sq * np.exp(-1j * np.angle(m))[..., None])
    var = orth.var(axis=-1, ddof=1)
    n = values.shape[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(var > 0, n * 4 * np.abs(m)**2 / var, 0.0)
    return np.angle(m) / 2, np.nan_to_num(q)


def profile(theta, q, times, rates):
    """|X(u)| for rates u; theta, q (..., K); rates (G,) rad/h -> (..., G)."""
    coef = (q / 4) * np.exp(2j * theta)
    kernel = np.exp(-2j * np.asarray(times)[:, None] * rates[None, :])
    return np.abs(coef @ kernel)


def plr_sets(values, times, truth_deg, rng):
    """values: (trials, K, n) complex. Returns booleans kept, both aliases excluded, and c*."""
    trials, K, n = values.shape
    t = np.asarray(times)
    targets = np.deg2rad(truth_deg + np.array([0.0, -dr.RIVAL, dr.RIVAL]))
    kept = np.empty(trials, bool)
    both = np.empty(trials, bool)
    crit = np.empty(trials)
    k_index = int(np.ceil(LEVEL * (B + 1))) - 1
    for lo in range(0, trials, CHUNK):
        v = values[lo:lo + CHUNK]
        m = len(v)
        theta, q = visit_stats(v)                                     # (m, K)
        grid_abs = profile(theta, q, t, GRID)                         # (m, G)
        top = grid_abs.max(axis=1)
        v_hat = GRID[np.argmax(grid_abs, axis=1)]
        at_targets = profile(theta, q, t, targets)                    # (m, 3)
        T = 2 * (top[:, None] - at_targets)
        idx = rng.integers(n, size=(m, B, K, n))
        sample = np.take_along_axis(np.broadcast_to(v[:, None], (m, B, K, n)), idx, axis=3)
        theta_b, q_b = visit_stats(sample)                            # (m, B, K)
        top_b = profile(theta_b, q_b, t, GRID).max(axis=2)            # (m, B)
        coef_b = (q_b / 4) * np.exp(2j * theta_b)
        at_hat = np.abs(np.einsum("mbk,mk->mb", coef_b, np.exp(-2j * t[None, :] * v_hat[:, None])))
        T_b = np.sort(2 * (top_b - at_hat), axis=1)
        c_star = T_b[:, k_index]
        kept[lo:lo + m] = T[:, 0] <= c_star
        both[lo:lo + m] = kept[lo:lo + m] & (T[:, 1] > c_star) & (T[:, 2] > c_star)
        crit[lo:lo + m] = c_star
    return kept, both, crit


def main():
    start = time.time()
    groups = dr.load_groups()
    drug, control = groups["drug"], groups["0303"]
    z_ctrl = dr.complex_matrix(list(control.values()), dr.START + dr.SPAN + 1)
    q_control = dr.per_cell_information(z_ctrl[:, dr.WINDOW])
    z = dr.complex_matrix([drug[i] for i in sorted(drug)], dr.START + dr.SPAN + 1)
    designs, psi60 = dr.plan(z, q_control)
    designs["PPS, treated weights, rivals from 10 deg/h"] = dr.dg.design_search(
        dr.per_cell_information(z[:, dr.WINDOW]), weighted=True, band=dr.dg.SIGN_BAND)[0]
    designs.update(TWINS)
    rng = np.random.default_rng(SEED)
    rows = []
    for n in BUDGETS:
        order = np.argsort(rng.random((TRIALS, len(z))), axis=1)[:, :3 * n].reshape(TRIALS, 3, n)
        for name, frames in designs.items():
            truth = dr.span_rate(z, frames)
            values = np.stack([z[order[:, slot], dr.START + f] for slot, f in enumerate(frames)], axis=1)
            kept, both, crit = plr_sets(values, np.asarray(frames) / 12, truth, rng)
            rows.append(dict(design=name, frames=" ".join(map(str, frames)), n=n, method="bootstrap-calibrated PLR",
                             reference_rate=truth, kept=float(kept.mean()), both_excluded=float(both.mean()),
                             median_critical_value=float(np.median(crit))))
            print(f"n={n:2d} {name:45s} kept {100 * kept.mean():5.1f}  both {100 * both.mean():5.1f}"
                  f"  ({time.time() - start:.0f} s)", flush=True)
    dr.write_csv(dr.RESULTS / "plr-bootstrap.csv", rows)


if __name__ == "__main__":
    main()
