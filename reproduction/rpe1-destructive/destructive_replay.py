"""Part 1. Destructive replays with separate reference tracks against the with-replacement protocol.

Within each population the tracks are split by hashed identifier into a gold-standard
half G, whose dense covariance-axis slope over the six-hour window is the truth
(the parallel live-imaging well), and a destructive half D. A destructive replay draws
3n distinct tracks from D and gives n to each visit, so no cell is measured twice. The
with-replacement protocol instead draws n tracks with replacement, independently at every
visit. Both protocols are evaluated on the same G and D.

    python destructive_replay.py            # writes results/destructive-*.csv(.gz)
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import common as cm

TRIALS = 5000
POPULATIONS = ("pooled",) + cm.ACQUISITIONS
PROTOCOLS = ("destructive", "replacement")
ALIAS_ERROR = 30.0      # degrees per hour: half the rival distance


def budgets(name, destructive_tracks):
    if name == "pooled":
        return (100,)
    return (50, 100) if destructive_tracks >= 300 else (50,)


def replay_block(zd, idx, origin, gold_slope, return_ties=False):
    """Events (trials, schedules, 4) and periodogram estimates (trials, schedules)."""
    cache = {}
    events, estimates, ties = [], [], []
    for frames in cm.SCHEDULES.values():
        centres, radii, zk = [], [], []
        for slot, frame in enumerate(frames):
            if (slot, frame) not in cache:
                values = zd[idx[:, slot], origin + frame]
                cache[slot, frame] = (*cm.wald_arcs(values), cm.moments(values))
            c, r, m = cache[slot, frame]
            centres.append(c)
            radii.append(r)
            zk.append(m)
        events.append(cm.evaluate(np.column_stack(centres), np.column_stack(radii), frames, gold_slope))
        estimate, tied = cm.periodogram_rate(np.column_stack(zk), frames, return_ties=True)
        estimates.append(estimate)
        ties.append(tied)
    if return_ties:
        return np.stack(events, axis=1), np.stack(estimates, axis=1), np.stack(ties, axis=1)
    return np.stack(events, axis=1), np.stack(estimates, axis=1)


def summarize(meta, events, estimates, gold_slope, reuse=None, ties=None):
    rows = []
    for s, schedule in enumerate(cm.SCHEDULES):
        counts = events[:, s].sum(axis=0)
        error = estimates[:, s] - gold_slope
        alias = int(np.sum(np.abs(error) >= ALIAS_ERROR))
        row = dict(meta, schedule=schedule, trials=len(events), gold_slope_deg_h=round(gold_slope, 6),
                   tied_estimates=int(ties[:, s].sum()) if ties is not None else "")
        for name, value in zip(cm.EVENTS, counts):
            lo, hi = cm.wilson(value, len(events))
            row.update({name: int(value), f"{name}_rate": value / len(events),
                        f"{name}_low": float(lo), f"{name}_high": float(hi)})
        lo, hi = cm.wilson(alias, len(events))
        row.update(alias_errors=alias, alias_rate=alias / len(events), alias_low=float(lo), alias_high=float(hi),
                   median_abs_error_deg_h=float(np.median(np.abs(error))))
        if reuse is not None:
            row.update(mean_distinct_tracks_per_visit=reuse[0], mean_tracks_shared_by_two_visits=reuse[1])
        else:
            row.update(mean_distinct_tracks_per_visit="", mean_tracks_shared_by_two_visits="")
        rows.append(row)
    return rows


def per_replay(meta, events, estimates):
    rows = []
    for s, schedule in enumerate(cm.SCHEDULES):
        for i in range(len(events)):
            e = events[i, s]
            rows.append(dict(meta, replay=i, schedule=schedule, kept=int(e[0]), kept_excl_up=int(e[1]),
                             kept_excl_lo=int(e[2]), kept_excl_both=int(e[3]),
                             estimate_deg_h=f"{estimates[i, s]:.4f}"))
    return rows


def run_population(item):
    pop_index, name = item
    tracks = cm.population(name)
    gold_ids, dest_ids = cm.split(sorted(tracks), (0.5, 0.5))
    zg = cm.complex_matrix(tracks, gold_ids, 79)
    zd = cm.complex_matrix(tracks, dest_ids, 79)
    summary, replays, golds = [], [], []
    for origin in cm.ORIGINS:
        gold = cm.dense_line(zg, origin)
        golds.append(dict(population=name, origin=origin, gold_tracks=len(gold_ids),
                          destructive_tracks=len(dest_ids), gold_slope_deg_h=gold["slope"],
                          gold_intercept_deg=gold["intercept"],
                          gold_max_abs_residual_deg=float(np.max(np.abs(gold["angle"] - gold["intercept"]
                                                                       - gold["slope"] * cm.TIMES))),
                          gold_min_gap=float(gold["gap"].min())))
        for n in budgets(name, len(dest_ids)):
            for pid, protocol in enumerate(PROTOCOLS):
                rng = np.random.default_rng(cm.seed(1, pop_index, origin, n, pid))
                sampler = cm.destructive_draws if protocol == "destructive" else cm.replacement_draws
                idx = sampler(rng, len(dest_ids), TRIALS, n)
                reuse = cm.reuse_statistics(idx[:1000])
                events, estimates, ties = replay_block(zd, idx, origin, gold["slope"], return_ties=True)
                meta = dict(population=name, tracks=len(tracks), gold_tracks=len(gold_ids),
                            destructive_tracks=len(dest_ids), origin=origin, n=n, protocol=protocol)
                summary += summarize(meta, events, estimates, gold["slope"], reuse, ties)
                replays += per_replay(meta, events, estimates)
    return name, summary, replays, golds


def split_halves_setting():
    """The test-cohort split (A reference, B held out) under both protocols."""
    test = cm.acquisitions()["0303"]
    protocol = json.loads((cm.PAPER / "source-data" / "rpe1" / "protocol.json").read_text())
    a_ids, b_ids = protocol["reference_track_ids"], protocol["held_out_track_ids"]
    za, zb = cm.complex_matrix(test, a_ids, 85), cm.complex_matrix(test, b_ids, 85)
    summary, replays = [], []
    for origin in cm.ORIGINS:
        ref = cm.dense_line(za, origin)
        settings = [("destructive", 50, TRIALS, cm.seed(1, 99, origin, 50, 0)),
                    ("replacement", 50, TRIALS, cm.seed(1, 99, origin, 50, 1)),
                    ("replacement-n100", 100, 10000, [cm.ORIGINAL_SEED, 1, origin, 100])]
        for protocol_name, n, trials, seed in settings:
            rng = np.random.default_rng(seed)
            sampler = cm.destructive_draws if protocol_name == "destructive" else cm.replacement_draws
            idx = sampler(rng, len(zb), trials, n)
            reuse = cm.reuse_statistics(idx[:1000])
            events, estimates, ties = replay_block(zb, idx, origin, ref["slope"], return_ties=True)
            meta = dict(population="0303-A/B (split halves)", tracks=358, gold_tracks=len(a_ids),
                        destructive_tracks=len(b_ids), origin=origin, n=n, protocol=protocol_name)
            summary += summarize(meta, events, estimates, ref["slope"], reuse, ties)
            replays += per_replay(meta, events, estimates)
    seeded = {(r["origin"], r["schedule"]): r for r in summary if r["protocol"] == "replacement-n100"}
    expected = {(6, "shifted"): (8360, 8309, 3178, 3144), (6, "equal"): (8396, 0, 0, 0),
                (0, "shifted"): (14, 2, 14, 2), (0, "equal"): (28, 0, 0, 0)}
    for key, values in expected.items():
        got = tuple(seeded[key][e] for e in cm.EVENTS)
        if got != values:
            raise AssertionError(f"With-replacement counts not reproduced for {key}: {got} != {values}")
    return summary, replays


def apls_check(trials=1000):
    """Agreement of the periodogram estimate with APLS (pps.amplitude_fit) on pooled replays."""
    from pps import amplitude_fit
    tracks = cm.population("pooled")
    gold_ids, dest_ids = cm.split(sorted(tracks), (0.5, 0.5))
    zg = cm.complex_matrix(tracks, gold_ids, 79)
    zd = cm.complex_matrix(tracks, dest_ids, 79)
    gold = cm.dense_line(zg, 6)
    rng = np.random.default_rng(cm.seed(1, 0, 6, 100, 0))
    idx = cm.destructive_draws(rng, len(dest_ids), TRIALS, 100)[:trials]
    _, periodogram = replay_block(zd, idx, 6, gold["slope"])
    rows = []
    for s, (schedule, frames) in enumerate(cm.SCHEDULES.items()):
        times = np.asarray(frames) / 12
        apls = np.empty(trials)
        for i in range(trials):
            mats = []
            for slot, frame in enumerate(frames):
                v = zd[idx[i, slot], 6 + frame]
                xy = np.column_stack([v.real, v.imag])
                xy = xy - xy.mean(axis=0)
                mats.append(xy.T @ xy / len(xy))
            fit = amplitude_fit(times, [100] * 3, np.array(mats), np.deg2rad(cm.DOMAIN), grid_size=1441)
            apls[i] = np.rad2deg(fit.rate)
        alias_p = np.abs(periodogram[:, s] - gold["slope"]) >= ALIAS_ERROR
        alias_a = np.abs(apls - gold["slope"]) >= ALIAS_ERROR
        rows.append(dict(schedule=schedule, trials=trials,
                         median_abs_difference_deg_h=float(np.median(np.abs(apls - periodogram[:, s]))),
                         within_1_deg_h=int(np.sum(np.abs(apls - periodogram[:, s]) <= 1)),
                         periodogram_alias_errors=int(alias_p.sum()), apls_alias_errors=int(alias_a.sum()),
                         both_alias=int(np.sum(alias_p & alias_a))))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    start = time.time()
    summary, replays, golds = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, s, r, g in pool.map(run_population, list(enumerate(POPULATIONS))):
            summary += s
            replays += r
            golds += g
            print(f"{name}: done ({time.time() - start:.0f} s)", flush=True)
    s, r = split_halves_setting()
    summary += s
    replays += r
    cm.write_csv(cm.RESULTS / "destructive-summary.csv", summary)
    cm.write_csv(cm.RESULTS / "destructive-gold.csv", golds)
    cm.write_csv(cm.RESULTS / "destructive-replays.csv.gz", replays)
    cm.write_csv(cm.RESULTS / "apls-check.csv", apls_check())
    print(f"{len(summary)} summary rows, {len(replays)} replay rows in {time.time() - start:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
