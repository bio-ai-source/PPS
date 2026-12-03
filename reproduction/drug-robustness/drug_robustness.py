"""Robustness of the information-weighted design for the palbociclib-treated RPE1 cohort.

    python drug-robustness/drug_robustness.py        # about 15 minutes

The 73 treated tracks (file prefixes 0304, n=30, and 0305, n=43; 10 nM palbociclib, a CDK4/6 inhibitor, according to
the source preprint) form a small finite cohort. Three analyses address what that implies.

R1  Cross-fitted (held-out) planning. Tracks are split by hashed identifier into halves A and B.
    Designs are planned on one half; destructive replays (2,000 per budget; 3n distinct tracks,
    n per visit) are drawn from the other half only and judged against that half's own dense
    rate (the rate of the population actually sampled). Both directions are run. Budgets
    n = 6, 8, 10 and 12 use 50-100% of the held-out half.
R2  Cohort bootstrap. 200 cohorts of 73 tracks are resampled with replacement; each is re-planned,
    its dense reference refitted, and 1,000 destructive replays are run at n = 12 and 24. The
    spread across cohorts measures how much the published comparison depends on the particular
    73 cells.
R3  Validity of per-visit arcs at small n (in-sample designs and dense reference of all 73
    tracks; 2,000 destructive replays per budget): delta-method angle arcs (published),
    studentized-bootstrap angle arcs (199 resamples), spatial-sign (direction-only) arcs, and
    sandwich moment ellipses. Reported: retention of the dense reference rate (coverage) and
    exclusion of both +-60 deg/h aliases.

Designs (window frames relative to 30 min after division): equal (0, 36, 72); shifted (0, 31, 72);
quarter turns (0, 18, 72) and (0, 54, 72); the unweighted spectral window over rival gaps of
30-180 deg/h; and PPS weighted by untreated (0303) or treated per-cell angular information over
the same band (as in rpe1-biology/drug.py). Each design's estimand is the dense axial rate over
its own span, with aliases at +-60 deg/h.

R4  Power curves for every design with delta-method and studentized-bootstrap arcs (n = 8-24).

Outputs (drug-robustness/results/): crossfit.csv, arc-validity.csv, power-curves.csv, cohort-bootstrap.csv.
"""
import hashlib
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER / "rpe1-reproduction"))
sys.path.insert(0, str(PAPER / "rpe1-biology"))

import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402

import drug as dg  # noqa: E402
from common import axial_slope, complex_matrix, load_groups, per_cell_information, write_csv  # noqa: E402
from replay import accepts, moment_arcs  # noqa: E402

RESULTS = HERE / "results"
SEED = 20261201
ALPHA_VISIT = 0.05 / 3
START, SPAN, RIVAL = dg.START, dg.SPAN, dg.RIVAL
WINDOW = START + np.arange(SPAN + 1)
FIXED = {"Equal": (0, 36, 72), "Shifted": (0, 31, 72), "Quarter turn, early": (0, 18, 72),
         "Quarter turn, late": (0, 54, 72)}


# ----------------------------------------------------------------------------- arcs
def angle_arcs(values, alpha=ALPHA_VISIT):
    return dg.angle_arcs(values, alpha)


def ellipse_arcs(values, alpha=ALPHA_VISIT):
    return moment_arcs(values, alpha)


def sign_arcs(values, alpha=ALPHA_VISIT):
    """Direction-only (spatial-sign) axis: arg mean(exp(2 i arg c)) / 2 with its delta-method error."""
    c = values - values.mean(axis=1, keepdims=True)
    u = np.exp(2j * np.angle(c))
    m = u.mean(axis=1)
    orth = np.imag(u * np.exp(-1j * np.angle(m))[:, None])
    se = orth.std(axis=1, ddof=1) / (2 * np.abs(m) * math.sqrt(values.shape[1]))
    half = norm.ppf(1 - alpha / 2) * se
    return np.angle(m) / 2, np.where(half >= np.pi / 2, np.pi / 2, half)


def _axis_and_se(values):
    c = values - values.mean(axis=-1, keepdims=True)
    sq = c**2
    m = sq.mean(axis=-1)
    orth = np.imag(sq * np.exp(-1j * np.angle(m))[..., None])
    se = orth.std(axis=-1, ddof=1) / (2 * np.abs(m) * math.sqrt(values.shape[-1]))
    return np.angle(m) / 2, se


def bootstrap_t_arcs(values, alpha=ALPHA_VISIT, resamples=199, rng=None, chunk=128):
    """Studentized-bootstrap arcs for the axis angle (wrapped deviations, symmetric arc)."""
    rng = np.random.default_rng(0) if rng is None else rng
    trials, n = values.shape
    centre, se = _axis_and_se(values)
    half = np.empty(trials)
    for lo in range(0, trials, chunk):
        block = values[lo:lo + chunk]
        size = len(block)
        idx = rng.integers(n, size=(size, resamples, n))
        sample = np.take_along_axis(np.broadcast_to(block[:, None, :], (size, resamples, n)), idx, axis=2)
        theta_b, se_b = _axis_and_se(sample)
        dev = (theta_b - centre[lo:lo + size, None] + np.pi / 2) % np.pi - np.pi / 2
        t = np.abs(dev) / np.maximum(se_b, 1e-12)
        t = np.where(np.isfinite(t), t, np.inf)          # degenerate resamples count as uninformative
        half[lo:lo + size] = np.quantile(t, 1 - alpha, axis=1) * se[lo:lo + size]
    half = np.where(np.isfinite(half), half, np.pi / 2)
    return centre, np.where(half >= np.pi / 2, np.pi / 2, half)


ARCS = {"angle (delta method)": angle_arcs, "angle (studentized bootstrap)": bootstrap_t_arcs,
        "direction only (spatial sign)": sign_arcs, "moment ellipse (Wald)": ellipse_arcs}


# ----------------------------------------------------------------------------- planning and truth
def plan(z_plan, q_control):
    q = per_cell_information(z_plan[:, WINDOW])
    designs = dict(FIXED)
    designs["Unweighted window"] = dg.design_search(q, weighted=False)[0]
    designs["PPS, untreated weights"] = dg.design_search(q_control, weighted=True)[0]
    designs["PPS, treated weights"] = dg.design_search(q, weighted=True)[0]
    psi60 = {k: float(dg.psi_per_cell(v, q[list(v)], RIVAL)[0]) for k, v in designs.items()}
    return designs, psi60


def span_rate(z, frames):
    w = z[:, START + frames[0]:START + frames[-1] + 1]
    c = w - w.mean(axis=0)
    return float(axial_slope(np.mean(c**2, 0), np.mean(np.abs(c)**2, 0)))


def replay_events(z_pool, frames, truth, n, trials, rng, method="angle (delta method)", draw=None):
    """Destructive replays: each trial uses 3n distinct rows of z_pool (n per visit)."""
    rows = len(z_pool)
    if draw is None:
        order = np.argsort(rng.random((trials, rows)), axis=1)[:, :3 * n]
        draw = order.reshape(trials, 3, n)
    times = np.asarray(frames) / 12
    rates = np.deg2rad(truth + np.array([0.0, -RIVAL, RIVAL]))
    arcs = ARCS[method]
    centres, radii = [], []
    for slot, f in enumerate(frames):
        values = z_pool[draw[:, slot], START + f]
        if method == "angle (studentized bootstrap)":
            c, r = arcs(values, rng=rng)
        else:
            c, r = arcs(values)
        centres.append(c)
        radii.append(r)
    inc = accepts(np.column_stack(centres), np.column_stack(radii), times, rates)
    kept, minus, plus = inc.T
    return dict(kept=kept, both=kept & ~minus & ~plus, minus=kept & ~minus), draw


def hashed_halves(ids):
    order = sorted(ids, key=lambda k: hashlib.sha256(("pps-drug-split:" + k).encode()).hexdigest())
    half = len(order) // 2 + len(order) % 2
    return order[:half], order[half:]


# ----------------------------------------------------------------------------- analyses
def crossfit(drug, q_control, rng):
    a_ids, b_ids = hashed_halves(sorted(drug))
    rows = []
    for fold, (plan_ids, eval_ids) in enumerate(((a_ids, b_ids), (b_ids, a_ids))):
        z_plan = complex_matrix([drug[i] for i in plan_ids], START + SPAN + 1)
        z_eval = complex_matrix([drug[i] for i in eval_ids], START + SPAN + 1)
        designs, psi60 = plan(z_plan, q_control)
        for n in (6, 8, 10, 12):
            draw = None
            for name, frames in designs.items():
                truth = span_rate(z_eval, frames)        # the sampled (held-out) population's own dense rate
                for method in ("angle (delta method)", "angle (studentized bootstrap)"):
                    ev, draw = replay_events(z_eval, frames, truth, n, 2000, rng, method, draw)
                    rows.append(dict(fold=fold + 1, planning_tracks=len(plan_ids), held_out_tracks=len(eval_ids),
                                     n=n, sampling_fraction=round(3 * n / len(eval_ids), 3), design=name,
                                     frames=" ".join(map(str, frames)), arc_method=method,
                                     psi60_per_cell_planning=psi60[name], reference_rate=truth,
                                     kept=float(ev["kept"].mean()), both_excluded=float(ev["both"].mean()),
                                     minus60_excluded=float(ev["minus"].mean()),
                                     both_vector=ev["both"]))
    # paired differences on matched draws: PPS treated minus each alternative, averaged over folds
    out = []
    for r in rows:
        ref = next(x for x in rows if x["fold"] == r["fold"] and x["n"] == r["n"] and x["arc_method"] == r["arc_method"]
                   and x["design"] == "PPS, treated weights")
        diff = ref["both_vector"].astype(float) - r["both_vector"].astype(float)
        se = diff.std(ddof=1) / math.sqrt(len(diff))
        rec = {k: v for k, v in r.items() if k != "both_vector"}
        rec.update(pps_treated_minus_design=float(diff.mean()), difference_low=float(diff.mean() - 1.96 * se),
                   difference_high=float(diff.mean() + 1.96 * se))
        out.append(rec)
    return out


def cohort_bootstrap(drug, q_control, rng, cohorts=200, trials=1000):
    ids = sorted(drug)
    z_all = complex_matrix([drug[i] for i in ids], START + SPAN + 1)
    rows = []
    for b in range(cohorts):
        pick = rng.integers(len(ids), size=len(ids))
        z = z_all[pick]
        designs, psi60 = plan(z, q_control)
        for n in (12, 24):
            draw = None
            record = dict(cohort=b, n=n)
            for name in ("Unweighted window", "PPS, untreated weights", "PPS, treated weights", "Quarter turn, early",
                         "Equal", "Shifted"):
                frames = designs[name]
                truth = span_rate(z, frames)
                ev, draw = replay_events(z, frames, truth, n, trials, rng, "angle (delta method)", draw)
                key = name.lower().replace(", ", "_").replace(" ", "_")
                record[f"{key}_frames"] = " ".join(map(str, frames))
                record[f"{key}_kept"] = float(ev["kept"].mean())
                record[f"{key}_both"] = float(ev["both"].mean())
                record[f"{key}_psi60"] = psi60[name]
            rows.append(record)
        if b % 20 == 19:
            print(f"  cohort bootstrap {b + 1}/{cohorts}", flush=True)
    return rows


def arc_validity(drug, control, q_control, rng):
    ids = sorted(drug)
    z_all = complex_matrix([drug[i] for i in ids], START + SPAN + 1)
    designs, _ = plan(z_all, q_control)
    z_ctrl = complex_matrix(list(control.values()), START + SPAN + 1)
    rows = []
    cohorts = (("treated (73 tracks)", z_all, ("PPS, treated weights", "Unweighted window"), (6, 8, 12, 16, 24)),
               ("untreated 0303 (358 tracks)", z_ctrl, ("Quarter turn, late", "Quarter turn, early"), (6, 12, 24, 48)))
    for label, z, names, budgets in cohorts:
        for name in names:
            frames = designs[name]
            truth = span_rate(z, frames)
            for n in budgets:
                draw = None
                for method in ARCS:
                    ev, draw = replay_events(z, frames, truth, n, 2000, rng, method, draw)
                    rows.append(dict(cohort=label, design=name, frames=" ".join(map(str, frames)), n=n, arc_method=method,
                                     sampling_fraction=round(3 * n / len(z), 3), reference_rate=truth,
                                     kept=float(ev["kept"].mean()), both_excluded=float(ev["both"].mean()),
                                     minus60_excluded=float(ev["minus"].mean())))
            print(f"  arc validity {label} {name} done", flush=True)
    return rows


def power_curves(drug, q_control, rng):
    """R4: in-sample designs, destructive replays at several budgets, delta-method and bootstrap-t arcs."""
    ids = sorted(drug)
    z = complex_matrix([drug[i] for i in ids], START + SPAN + 1)
    designs, psi60 = plan(z, q_control)
    designs["PPS, treated weights, rivals from 10 deg/h"] = dg.design_search(
        per_cell_information(z[:, WINDOW]), weighted=True, band=dg.SIGN_BAND)[0]
    rows = []
    for n in (8, 12, 16, 20, 24):
        draw = None
        for name, frames in designs.items():
            truth = span_rate(z, frames)
            for method in ("angle (delta method)", "angle (studentized bootstrap)"):
                ev, draw = replay_events(z, frames, truth, n, 2000, rng, method, draw)
                rows.append(dict(design=name, frames=" ".join(map(str, frames)), n=n, arc_method=method,
                                 psi60_per_cell=psi60.get(name, float("nan")), reference_rate=truth,
                                 kept=float(ev["kept"].mean()), both_excluded=float(ev["both"].mean()),
                                 minus60_excluded=float(ev["minus"].mean())))
        print(f"  power curves n={n} done", flush=True)
    return rows


def main():
    start = time.time()
    groups = load_groups()
    drug, control = groups["drug"], groups["0303"]
    z_ctrl = complex_matrix(list(control.values()), START + SPAN + 1)
    q_control = per_cell_information(z_ctrl[:, WINDOW])
    RESULTS.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    write_csv(RESULTS / "crossfit.csv", crossfit(drug, q_control, rng))
    print(f"cross-fitting done ({time.time() - start:.0f} s)", flush=True)
    write_csv(RESULTS / "arc-validity.csv", arc_validity(drug, control, q_control, rng))
    print(f"arc validity done ({time.time() - start:.0f} s)", flush=True)
    write_csv(RESULTS / "power-curves.csv", power_curves(drug, q_control, rng))
    print(f"power curves done ({time.time() - start:.0f} s)", flush=True)
    write_csv(RESULTS / "cohort-bootstrap.csv", cohort_bootstrap(drug, q_control, rng))
    print(f"finished ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
