"""Planning destructive snapshot schedules with little or no pilot data (nine RPE1 acquisitions).

    python pilot-light/ladder.py            # about 10 minutes with 4 workers

For each untreated acquisition and both window origins, the middle visit of a three-visit
schedule (0, t, 6 h) is chosen by rules that use progressively less information from the
target experiment. Every choice is scored on the same without-replacement destructive
replays (identical draws to Supplementary Note 6, so results are paired) against the same
slope of the held-out reference tracks.

Planning rules (inputs in brackets)
  dense pilot     [20% of target tracks imaged every 5 min] the prospective plan
  snapshot pilot  [four fixed-cell snapshots of 15 target pilot cells at 0, 2, 4 and 6 h; no
                  tracking, 60 cells in total] per-cell angular information at the four times
                  (sandwich formula), log-linearly interpolated; the middle visit maximizes
                  the tolerance-aware separation D_eta(60 deg/h) of Supplementary Note 3 with
                  eta declared from historical acquisitions; 200 independent pilot draws
  historical      [the other eight acquisitions only] Gaussian snapshot-moment prediction as
                  for the dense pilot; slope uncertainty is the between-acquisition s.d.
  prior only      [rate domain and rival only] flat information: the two quarter-turn optima
                  tie under time reversal and are scored as a random tie-break (their mean)
  fixed           equal (3 h), shifted (2 h 35 min), quarter turns (1.5 h and 4.5 h)
Tolerances added to every per-visit Wald arc: none; the dense pilot's own tolerance eta_P;
the historical tolerance eta_H (largest required tolerance of the other eight acquisitions
at the schedule); and a generic 10 degrees.

Outputs (pilot-light/results/): ladder-middle-scan.csv (every middle visit, every tolerance),
ladder-rules.csv (rule by acquisition), ladder-historical-predictions.csv (budget
predictions from history versus observation).
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER / "rpe1-destructive"))

import numpy as np  # noqa: E402

import common as cm  # noqa: E402
from prospective_prediction import FRACTIONS, MIDDLE, TRIALS, Pilot, gaussian_prediction, plan  # noqa: E402

RESULTS = HERE / "results"
MC = 4000
SNAPSHOT_FRAMES = (0, 24, 48, 72)
SNAPSHOT_CELLS = 15
SNAPSHOT_DRAWS = 200
GENERIC_TOLERANCE = 10.0
FIXED = {"equal": 36, "shifted": 31, "quarter-early": 18, "quarter-late": 54}
PHASES = np.linspace(0, np.pi, 721, endpoint=False)


def per_cell_information(values):
    """Sandwich per-cell angular information 4|m|^2 / Var(Im(c^2 e^{-i arg m})) of one snapshot."""
    c = values - values.mean()
    square = c**2
    m = square.mean()
    orthogonal = np.imag(square * np.exp(-1j * np.angle(m)))
    return 4 * abs(m)**2 / max(np.var(orthogonal, ddof=1), 1e-12)


def d_eta(q, frames, gap_deg_h, eta_deg):
    """Tolerance-aware closest-law separation (twice the KL divergence), Supplementary Note 3."""
    t = np.asarray(frames) / 12
    h = np.deg2rad(gap_deg_h)
    x = PHASES[:, None] + h * t[None, :]
    d = np.abs((x + np.pi / 2) % np.pi - np.pi / 2)              # distance to the nearest multiple of pi
    shrunk = np.maximum(d - 2 * np.deg2rad(eta_deg), 0)
    return float(np.min(np.sin(shrunk)**2 @ np.asarray(q)))


def published_middles():
    rows = cm.read_csv(PAPER / "rpe1-destructive" / "results" / "prospective-predictions.csv")
    return {(r["acquisition"].zfill(4), int(r["origin"]), int(r["n"])): int(r["middle_frame"])
            for r in rows if r["schedule"] == "planned"}


def historical_inputs(name, origin):
    """Pooled other-acquisition pilot, between-acquisition slope s.d. and per-schedule tolerance."""
    groups = cm.acquisitions()
    others = [a for a in cm.ACQUISITIONS if a != name]
    lines = {}
    pooled = []
    for a in others:
        z = cm.complex_matrix(groups[a], sorted(groups[a]), 79)
        lines[a] = cm.dense_line(z, origin)
        pooled.append(z)
    pilot = Pilot(np.concatenate(pooled), origin)
    slope_sd = float(np.std([lines[a]["slope"] for a in others], ddof=1))

    def tolerance(frames):
        return max(cm.required_tolerance(lines[a]["angle"], frames, lines[a]["slope"]) for a in others)

    return pilot, slope_sd, tolerance


def run(item):
    ai, name = item
    tracks = cm.population(name)
    pilot_ids, gold_ids, dest_ids = cm.split(sorted(tracks), FRACTIONS)
    zp = cm.complex_matrix(tracks, pilot_ids, 79)
    zg = cm.complex_matrix(tracks, gold_ids, 79)
    zd = cm.complex_matrix(tracks, dest_ids, 79)
    middles_published = published_middles()
    scan_rows, rule_rows, pred_rows = [], [], []
    for origin in cm.ORIGINS:
        gold = cm.dense_line(zg, origin)
        dense_pilot = Pilot(zp, origin)
        hist_pilot, hist_sd, hist_tol = historical_inputs(name, origin)
        rng = np.random.default_rng(cm.seed(41, ai, origin))
        normals = rng.standard_normal((MC, 3, 2))
        shifts = rng.standard_normal(MC)
        tol_hist = {m: hist_tol((0, m, 72)) for m in MIDDLE}
        tol_dense = {m: dense_pilot.tolerance((0, m, 72)) for m in MIDDLE}

        # snapshot pilots: 4 x 15 distinct pilot cells, one fixed-cell snapshot per time
        snap_rng = np.random.default_rng(cm.seed(42, ai, origin))
        snapshot_choice = []
        t_all = np.arange(73) / 12
        t_snap = np.asarray(SNAPSHOT_FRAMES) / 12
        for _ in range(SNAPSHOT_DRAWS):
            order = snap_rng.permutation(len(zp))[:len(SNAPSHOT_FRAMES) * SNAPSHOT_CELLS]
            q_snap = [per_cell_information(zp[order[j * SNAPSHOT_CELLS:(j + 1) * SNAPSHOT_CELLS], origin + f])
                      for j, f in enumerate(SNAPSHOT_FRAMES)]
            q_hat = np.exp(np.interp(t_all, t_snap, np.log(q_snap)))
            scores = [(d_eta(q_hat[[0, m, 72]], (0, m, 72), cm.RIVAL, tol_hist[m]),
                       cm.psi(cm.RIVAL, (0, m, 72), np.sqrt(q_hat[[0, m, 72]] / (4 + q_hat[[0, m, 72]])), 1), m)
                      for m in MIDDLE]
            snapshot_choice.append(max(scores)[2])
        flat_scores = {m: d_eta(np.ones(3), (0, m, 72), cm.RIVAL, GENERIC_TOLERANCE) for m in MIDDLE}
        best_flat = max(flat_scores.values())
        prior_choice = [m for m, s in flat_scores.items() if s >= best_flat - 1e-9]

        for n in ((50, 100) if len(dest_ids) >= 300 else (50,)):
            draw_rng = np.random.default_rng(cm.seed(3, ai, origin, n, 1))     # held-out destructive draws
            idx = cm.destructive_draws(draw_rng, len(dest_ids), TRIALS, n)
            first = cm.wald_arcs(zd[idx[:, 0], origin])
            last = cm.wald_arcs(zd[idx[:, 2], origin + 72])
            success = {}
            for m in MIDDLE:
                middle = cm.wald_arcs(zd[idx[:, 1], origin + m])
                centres = np.column_stack([first[0], middle[0], last[0]])
                radii = np.column_stack([first[1], middle[1], last[1]])
                frames = (0, m, 72)
                for tol_name, tol in (("none", 0.0), ("dense pilot", tol_dense[m]), ("historical", tol_hist[m]),
                                      ("generic 10 deg", GENERIC_TOLERANCE)):
                    events = cm.evaluate(centres, radii, frames, gold["slope"], tol).mean(axis=0)
                    success[m, tol_name] = events
                    scan_rows.append(dict(acquisition=name, origin=origin, n=n, middle_frame=m, middle_h=m / 12,
                                          tolerance=tol_name, tolerance_deg=round(tol, 4),
                                          overlap_threshold_deg=cm.overlap_threshold(frames),
                                          **{e: float(v) for e, v in zip(cm.EVENTS, events)}))
            # historical plan and its budget predictions
            hist_middle, _ = plan(hist_pilot, n, normals, shifts, hist_sd)
            for schedule, m in dict(FIXED, **{"historical plan": hist_middle,
                                               "dense-pilot plan": middles_published[name, origin, n]}).items():
                frames = (0, m, 72)
                pred = gaussian_prediction(hist_pilot, frames, n, hist_sd, normals, shifts)
                obs = success[m, "none"]
                pred_rows.append(dict(acquisition=name, origin=origin, n=n, schedule=schedule, middle_frame=m,
                                      **{f"pred_{e}": float(p) for e, p in zip(cm.EVENTS, pred)},
                                      **{f"obs_{e}": float(o) for e, o in zip(cm.EVENTS, obs)}))
            rules = {"dense pilot": [middles_published[name, origin, n]],
                     "snapshot pilot": snapshot_choice,
                     "historical": [hist_middle],
                     "prior only": prior_choice,
                     **{k: [m] for k, m in FIXED.items()}}
            for rule, choices in rules.items():
                for tol_name in ("none", "dense pilot", "historical", "generic 10 deg"):
                    events = np.mean([success[m, tol_name] for m in choices], axis=0)
                    early = np.mean([m < 36 for m in choices])
                    rule_rows.append(dict(acquisition=name, origin=origin, n=n, rule=rule, tolerance=tol_name,
                                          middle_frames=" ".join(str(m) for m in sorted(set(choices))),
                                          share_early_middle=float(early),
                                          median_middle_h=float(np.median(choices)) / 12,
                                          **{e: float(v) for e, v in zip(cm.EVENTS, events)}))
    return name, scan_rows, rule_rows, pred_rows


def main():
    start = time.time()
    scans, rules, preds = [], [], []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for name, s, r, p in pool.map(run, list(enumerate(cm.ACQUISITIONS))):
            scans += s
            rules += r
            preds += p
            print(f"{name} done ({time.time() - start:.0f} s)", flush=True)
    cm.write_csv(RESULTS / "ladder-middle-scan.csv", scans)
    cm.write_csv(RESULTS / "ladder-rules.csv", rules)
    cm.write_csv(RESULTS / "ladder-historical-predictions.csv", preds)
    print(f"Finished in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
