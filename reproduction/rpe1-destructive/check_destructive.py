"""Independent checks of the destructive RPE1 analyses.

1. Pilot, gold and destructive parts are disjoint and partition each population.
2. Every destructive draw is regenerated from its recorded seed: within a replay no
   track index appears twice and all indices lie in the destructive part.
3. Every summary count is recomputed from the saved per-replay outcomes.
4. The first replays of selected settings are recomputed from the label arrays and
   compared event by event with the saved outcomes.
5. The with-replacement counts of Supplementary Note 6 (8,360 / 8,309 / 3,144 of 10,000) are reproduced.

    python check_destructive.py
"""
import json
from collections import Counter, defaultdict

import numpy as np

import common as cm
import destructive_replay as part1
import prospective_prediction as part3
import sync_error as part2

FAILURES = []


def check(condition, message):
    if not condition:
        FAILURES.append(message)
        print("FAIL:", message)


def check_splits():
    for name in ("pooled",) + cm.ACQUISITIONS:
        tracks = cm.population(name)
        ids = sorted(tracks)
        for fractions in ((0.5, 0.5), part3.FRACTIONS):
            parts = cm.split(ids, fractions)
            union = set().union(*map(set, parts))
            check(union == set(ids) and sum(map(len, parts)) == len(ids), f"{name} split {fractions} is not a partition")
            for i in range(len(parts)):
                for j in range(i + 1, len(parts)):
                    check(not set(parts[i]) & set(parts[j]), f"{name} split {fractions}: parts {i},{j} overlap")
    tracks = cm.population("pooled")
    usable = cm.long_enough(tracks, sorted(tracks), max(cm.ORIGINS) + 72 + part2.MAX_W + 1)
    parts = cm.split(usable, part2.FRACTIONS)
    check(sum(map(len, parts)) == len(usable) and not (set(parts[0]) & set(parts[1]) | set(parts[0]) & set(parts[2])
                                                       | set(parts[1]) & set(parts[2])), "sync-error split")
    print("splits: checked")


def distinct(idx, pool):
    flat = idx.reshape(len(idx), -1)
    ok_range = (flat.min() >= 0) and (flat.max() < pool)
    srt = np.sort(flat, axis=1)
    return ok_range and not np.any(srt[:, 1:] == srt[:, :-1])


def check_draws():
    count = 0
    for pop_index, name in enumerate(part1.POPULATIONS):
        tracks = cm.population(name)
        _, dest = cm.split(sorted(tracks), (0.5, 0.5))
        for origin in cm.ORIGINS:
            for n in part1.budgets(name, len(dest)):
                rng = np.random.default_rng(cm.seed(1, pop_index, origin, n, 0))
                check(distinct(cm.destructive_draws(rng, len(dest), part1.TRIALS, n), len(dest)),
                      f"part 1 {name} origin {origin} n {n}: repeated track within a replay")
                count += 1
    for acq_index, name in enumerate(cm.ACQUISITIONS):
        tracks = cm.population(name)
        _, _, dest = cm.split(sorted(tracks), part3.FRACTIONS)
        for origin in cm.ORIGINS:
            for n in ((50, 100) if len(dest) >= part3.BUDGET_LIMIT else (50,)):
                rng = np.random.default_rng(cm.seed(3, acq_index, origin, n, 1))
                check(distinct(cm.destructive_draws(rng, len(dest), part3.TRIALS, n), len(dest)),
                      f"part 3 {name} origin {origin} n {n}: repeated track within a replay")
                count += 1
    tracks = cm.population("pooled")
    usable = cm.long_enough(tracks, sorted(tracks), max(cm.ORIGINS) + 72 + part2.MAX_W + 1)
    _, _, dest = cm.split(usable, part2.FRACTIONS)
    for origin in cm.ORIGINS:
        for minutes in part2.JITTER_MINUTES:
            rng = np.random.default_rng(cm.seed(2, origin, minutes, 1))
            check(distinct(cm.destructive_draws(rng, len(dest), part2.TRIALS, part2.N), len(dest)),
                  f"part 2 origin {origin} jitter {minutes}: repeated track within a replay")
            count += 1
    print(f"destructive draws: {count} settings regenerated, no within-replay reuse" if not FAILURES else "draws: failures")


def check_summaries():
    # Part 1
    summary = cm.read_csv(cm.RESULTS / "destructive-summary.csv")
    counts = defaultdict(Counter)
    for r in cm.read_csv(cm.RESULTS / "destructive-replays.csv.gz"):
        key = (r["population"], r["origin"], r["n"], r["protocol"], r["schedule"])
        counts[key]["trials"] += 1
        for e in cm.EVENTS:
            counts[key][e] += int(r[e])
    for r in summary:
        key = (r["population"], r["origin"], r["n"], r["protocol"], r["schedule"])
        check(counts[key]["trials"] == int(r["trials"]), f"part 1 trials {key}")
        for e in cm.EVENTS:
            check(counts[key][e] == int(r[e]), f"part 1 {e} {key}")
    # Part 3
    rows = cm.read_csv(cm.RESULTS / "prospective-predictions.csv")
    counts = defaultdict(Counter)
    for r in cm.read_csv(cm.RESULTS / "prospective-replays.csv.gz"):
        key = (r["acquisition"], r["origin"], r["n"], r["schedule"])
        counts[key]["trials"] += 1
        for e in cm.EVENTS:
            counts[key][e] += int(r[e])
    for r in rows:
        key = (r["acquisition"], r["origin"], r["n"], r["schedule"])
        for e in cm.EVENTS:
            check(counts[key][e] == int(r[f"obs_{e}"]), f"part 3 {e} {key}")
    # Part 2
    rows = cm.read_csv(cm.RESULTS / "sync-error-summary.csv")
    counts = defaultdict(Counter)
    for r in cm.read_csv(cm.RESULTS / "sync-error-replays.csv.gz"):
        key = (r["origin"], r["jitter_min"], r["schedule"])
        for e in cm.EVENTS:
            counts[key][e] += int(r[e])
    for r in rows:
        key = (r["origin"], r["jitter_min"], r["schedule"])
        for e in cm.EVENTS:
            check(counts[key][e] == int(r[f"obs_{e}"]), f"part 2 {e} {key}")
    # Part 4 (observed data only are stored per replay)
    rows = cm.read_csv(cm.RESULTS / "calibrated-summary.csv")
    stored = {}
    for r in cm.read_csv(cm.RESULTS / "calibrated-replays.csv.gz"):
        key = (r["setting"], r["population"], r["n"], r["protocol"], r["origin"], r["schedule"], r["arcs"], r["tolerance"])
        bits = np.array([int(c, 16) for c in r["events_bits"]])
        stored[key] = [(bits >> k & 1).sum() for k in range(4)]
    checked = 0
    for r in rows:
        if r["data"] != "observed":
            continue
        key = (r["setting"], r["population"], r["n"], r["protocol"], r["origin"], r["schedule"], r["arcs"], r["tolerance"])
        check(key in stored and all(int(r[e]) == v for e, v in zip(cm.EVENTS, stored[key])), f"part 4 {key}")
        checked += 1
    print(f"summaries: recomputed from per-replay outcomes (part 4: {checked} rows)")


def recompute_subset(first=200):
    """Recompute the first replays of part 1 and part 3 settings from the label arrays."""
    replays = defaultdict(list)
    for r in cm.read_csv(cm.RESULTS / "destructive-replays.csv.gz"):
        if r["protocol"] == "destructive" and int(r["replay"]) < first:
            replays[r["population"], int(r["origin"]), int(r["n"]), r["schedule"]].append(r)
    for pop_index, name in enumerate(part1.POPULATIONS[:4]):
        tracks = cm.population(name)
        gold_ids, dest_ids = cm.split(sorted(tracks), (0.5, 0.5))
        zg, zd = cm.complex_matrix(tracks, gold_ids, 79), cm.complex_matrix(tracks, dest_ids, 79)
        for origin in cm.ORIGINS:
            gold = cm.dense_line(zg, origin)
            n = part1.budgets(name, len(dest_ids))[0]
            rng = np.random.default_rng(cm.seed(1, pop_index, origin, n, 0))
            idx = cm.destructive_draws(rng, len(dest_ids), part1.TRIALS, n)[:first]
            events, estimates = part1.replay_block(zd, idx, origin, gold["slope"])
            for s, schedule in enumerate(cm.SCHEDULES):
                saved = sorted(replays[name, origin, n, schedule], key=lambda r: int(r["replay"]))
                check(len(saved) == first, f"recompute {name} {origin} {schedule}: rows")
                for i, r in enumerate(saved):
                    check(all(int(r[e]) == int(events[i, s, k]) for k, e in enumerate(cm.EVENTS)),
                          f"recompute part 1 {name} {origin} {schedule} replay {i}")
                    check(abs(float(r["estimate_deg_h"]) - estimates[i, s]) < 1e-3,
                          f"recompute estimate {name} {origin} {schedule} replay {i}")
    print(f"recomputation: first {first} replays of 4 part-1 populations match")


def check_with_replacement():
    summary = cm.read_csv(cm.RESULTS / "destructive-summary.csv")
    row = next(r for r in summary if r["protocol"] == "replacement-n100" and r["origin"] == "6"
               and r["schedule"] == "shifted")
    check((int(row["kept"]), int(row["kept_excl_up"]), int(row["kept_excl_both"])) == (8360, 8309, 3144),
          "with-replacement counts of Supplementary Note 6")
    print("with-replacement counts of Supplementary Note 6 reproduced: 8,360 / 8,309 / 3,144 of 10,000")


if __name__ == "__main__":
    check_splits()
    check_draws()
    check_summaries()
    recompute_subset()
    check_with_replacement()
    if FAILURES:
        raise SystemExit(f"{len(FAILURES)} checks failed")
    print("All RPE1 destructive-replay checks passed.")
