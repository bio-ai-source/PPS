"""Part 4. Bootstrap-calibrated visit arcs against asymptotic Wald arcs.

For every replay and visit, the bootstrap arc is centred on the sample axis and its
half-width is half the (1 - alpha_k) quantile, alpha_k = 1 - 0.95^(1/3), of the absolute
doubled-angle deviation of the axis over B = 399 resamples of that visit's n cells.
Wald arcs (level 0.05/3) and bootstrap arcs are compared on the same draws, on the
observed clouds and on the 'aligned' diagnostic in which every frame of the
destructive population is rotated so that its population axis lies on the gold line
(rotation moves the arc centre and leaves both half-widths unchanged). A declared
tolerance taken from the pilot (or, for the split halves, from the reference
half) widens every arc before projection.

    python calibrated_sets.py
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import common as cm
from prospective_prediction import FRACTIONS, Pilot, plan

RESAMPLES = 399
TRIALS = 5000


def arcs_for(zd, idx, origin, frames_set, rng):
    """Wald and bootstrap arcs for every (slot, frame) needed by the schedules."""
    out = {}
    for slot, frame in sorted(frames_set):
        values = zd[idx[:, slot], origin + frame]
        out[slot, frame] = dict(wald=cm.wald_arcs(values), bootstrap=cm.bootstrap_arcs(values, rng, resamples=RESAMPLES))
    return out


def run_setting(label, zd, idx, origin, schedules, gold, aligned_adjust, tolerances, rng, meta):
    frames_set = {(slot, f) for frames in schedules.values() for slot, f in enumerate(frames)}
    arcs = arcs_for(zd, idx, origin, frames_set, rng)
    rows, replays = [], []
    for schedule, frames in schedules.items():
        for method in ("wald", "bootstrap"):
            centres = np.column_stack([arcs[slot, f][method][0] for slot, f in enumerate(frames)])
            radii = np.column_stack([arcs[slot, f][method][1] for slot, f in enumerate(frames)])
            for data in ("observed", "aligned"):
                c = centres if data == "observed" else centres + np.deg2rad(aligned_adjust[list(frames)])[None, :]
                for tol_name, tol in (("none", 0.0), ("declared", tolerances[schedule])):
                    events = cm.evaluate(c, radii, frames, gold["slope"], tol)
                    counts = events.sum(axis=0)
                    row = dict(meta, setting=label, origin=origin, schedule=schedule, middle_frame=frames[1],
                               arcs=method, data=data, tolerance=tol_name, tolerance_deg=float(tol if tol_name != "none" else 0),
                               trials=len(events), median_halfwidth_deg=float(np.rad2deg(np.median(radii))))
                    for e, v in zip(cm.EVENTS, counts):
                        lo, hi = cm.wilson(v, len(events))
                        row.update({e: int(v), f"{e}_rate": v / len(events), f"{e}_low": float(lo), f"{e}_high": float(hi)})
                    rows.append(row)
                    if data == "observed":
                        packed = events @ np.array([1, 2, 4, 8])
                        replays.append(dict(meta, setting=label, origin=origin, schedule=schedule, arcs=method,
                                            tolerance=tol_name, events_bits="".join(f"{v:x}" for v in packed)))
    return rows, replays


def aligned_adjustment(zd, origin, gold):
    """Per-frame rotation (deg) that puts the destructive population axis on the gold line."""
    population = cm.dense_line(zd, origin)
    return gold["intercept"] + gold["slope"] * cm.TIMES - population["angle"]


def split_halves_setting():
    test = cm.acquisitions()["0303"]
    protocol = json.loads((cm.PAPER / "source-data" / "rpe1" / "protocol.json").read_text())
    za = cm.complex_matrix(test, protocol["reference_track_ids"], 85)
    zb = cm.complex_matrix(test, protocol["held_out_track_ids"], 85)
    rows, replays = [], []
    for origin in cm.ORIGINS:
        ref = cm.dense_line(za, origin)
        tolerances = {s: cm.required_tolerance(ref["angle"], f, ref["slope"]) for s, f in cm.SCHEDULES.items()}
        adjust = aligned_adjustment(zb, origin, ref)
        rng = np.random.default_rng(cm.seed(4, 99, origin))
        settings = (("replacement-n100", 100, 10000, [cm.ORIGINAL_SEED, 1, origin, 100]),
                    ("destructive", 50, TRIALS, cm.seed(4, 99, origin, 50)))
        for protocol_name, n, trials, seed in settings:
            draw = np.random.default_rng(seed)
            sampler = cm.destructive_draws if protocol_name == "destructive" else cm.replacement_draws
            idx = sampler(draw, len(zb), trials, n)
            meta = dict(population="0303-A/B (split halves)", n=n, protocol=protocol_name)
            r, rep = run_setting("split halves", zb, idx, origin, dict(cm.SCHEDULES), ref, adjust, tolerances, rng, meta)
            rows += r
            replays += rep
    return rows, replays


def run_population(item):
    index, name = item
    tracks = cm.population(name)
    pilot_ids, gold_ids, dest_ids = cm.split(sorted(tracks), FRACTIONS)
    zp, zg, zd = (cm.complex_matrix(tracks, ids, 79) for ids in (pilot_ids, gold_ids, dest_ids))
    n = 100 if name == "pooled" else 50
    rows, replays = [], []
    for origin in cm.ORIGINS:
        pilot = Pilot(zp, origin)
        gold = cm.dense_line(zg, origin)
        rng = np.random.default_rng(cm.seed(4, index, origin))
        # The planned middle visit uses the pilot only. For the nine acquisitions it is the
        # visit chosen prospectively in Part 3; the pooled cohort is planned here by the same rule.
        planned = {(r["acquisition"], int(r["origin"])): int(r["middle_frame"])
                   for r in cm.read_csv(cm.RESULTS / "prospective-predictions.csv")
                   if r["schedule"] == "planned" and int(r["n"]) == n}
        if (name, origin) in planned:
            middle = planned[name, origin]
        else:
            boot = [Pilot(zp[rng.integers(len(zp), size=len(zp))], origin).slope for _ in range(200)]
            slope_sd_gold = float(np.std(boot, ddof=1)) * np.sqrt(len(pilot_ids) / len(gold_ids))
            middle, _ = plan(pilot, n, rng.standard_normal((4000, 3, 2)), rng.standard_normal(4000), slope_sd_gold)
        schedules = dict(cm.SCHEDULES, planned=(0, middle, 72))
        tolerances = {s: pilot.tolerance(f) for s, f in schedules.items()}
        adjust = aligned_adjustment(zd, origin, gold)
        idx = cm.destructive_draws(np.random.default_rng(cm.seed(4, index, origin, n)), len(dest_ids), TRIALS, n)
        meta = dict(population=name, n=n, protocol="destructive")
        r, rep = run_setting("parallel wells", zd, idx, origin, schedules, gold, adjust, tolerances, rng, meta)
        rows += r
        replays += rep
    return name, rows, replays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    start = time.time()
    rows, replays = split_halves_setting()
    print(f"split halves done ({time.time() - start:.0f} s)", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, r, rep in pool.map(run_population, list(enumerate(("pooled",) + cm.ACQUISITIONS))):
            rows += r
            replays += rep
            print(f"{name} done ({time.time() - start:.0f} s)", flush=True)
    cm.write_csv(cm.RESULTS / "calibrated-summary.csv", rows)
    cm.write_csv(cm.RESULTS / "calibrated-replays.csv.gz", replays)
    print(f"Finished in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
