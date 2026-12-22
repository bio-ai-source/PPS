"""Reconstruct the schedule audit and verify selected replay summaries.

Run with Python >=3.10. The optional argument is the path to reproduction/.
Input files are archived study tables. This is an independent summary-level
check, not a rerun of the original imaging or sequencing analyses.
"""
import argparse
import csv
import math
import statistics as stat
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def classify(times):
    gaps = [b-a for a, b in pairwise(times)]
    step = math.gcd(*gaps)
    smallest = min(gaps)
    if 20*max(gaps) <= 21*smallest:
        kind = "equal"
    elif smallest == step and gaps.count(smallest) >= 2:
        kind = "lattice"
    else:
        positive = [t for t in times if t > 0]
        ratios = [b/a for a, b in pairwise(positive)]
        increasing = all(b >= a for a, b in pairwise(gaps))
        geometric = all(2*b >= 3*a for a, b in pairwise(gaps))
        quasi = (len(ratios) >= 2 and increasing and min(ratios) >= 1.5
                 and max(ratios) <= 1.5*min(ratios))
        kind = "geometric" if geometric or quasi else "irregular"
    return kind, step


def survey(root):
    base = root / "design-survey/results"
    ledger = read(base / "arm-screen.csv")
    included = {r["accession"] for r in ledger if r["decision"] == "Included"}
    samples = read(base / "arm-samples.csv")
    check(len(ledger) == len({r["accession"] for r in ledger}) == 311, "GSE screen")
    check(len({r["sample"] for r in samples}) == len(samples) == 373, "GSM count")
    times = defaultdict(set)
    for r in samples:
        minutes = 60*float(r["time_h"])
        check(math.isclose(minutes, round(minutes)), r["sample"])
        times[r["accession"]].add(round(minutes))
    arms = read(base / "arms.csv")
    check(len(arms) == len(included) == 35 and set(times) == included ==
          {r["accession"] for r in arms}, "selected GSEs")
    counts = Counter()
    for r in arms:
        gse = r["accession"]
        t = sorted(times[gse])
        check(len(t) == int(r["n_times"]) >= 3, gse)
        kind, step = classify(t)
        check(kind == r["schedule_class"], gse + " timing class")
        check(math.isclose(step/60, float(r["lattice_gap_h"])), gse + " GCD")
        check(math.isclose(180*60/step, float(r["first_alias_deg_per_h"]),
                           rel_tol=5e-6), gse + " first alias")
        counts[kind, step] += 1
    classes, steps = Counter(), Counter()
    for (kind, step), n in counts.items():
        classes[kind] += n
        steps[step/60] += n
    check(classes == Counter(equal=15, lattice=4, geometric=3, irregular=13),
          "schedule class counts")
    check(steps[24] == 21 and counts["irregular", 1440] == 11, "24-hour lattice")
    print("GEO: 311 screened, 35 selected, 373 unique samples.")
    print("Classes:", dict(sorted(classes.items())))
    print("Gap GCD in hours:", dict(sorted(steps.items())))
    print("Exactly 24 h: 21/35, including 11/13 irregular schedules.")
    print("First axial alias for these schedules under the model: 7.5 deg/h.")


def untreated(root):
    base = root / "rpe1-biology/results"
    rows = [r for r in read(base / "axis-tangent-summary.csv") if r["group"] != "drug"]
    check(len(rows) == 9 and sum(int(r["tracks"]) for r in rows) == 5525 and
          sum(int(r["excluded_short"]) for r in rows) == 21, "tangent subset")
    groups = defaultdict(list)
    for r in read(base / "within-acquisition-strata.csv"):
        groups[r["group"]].append((float(r["mean_g1"]), float(r["slope_deg_h"])))
    coef = [stat.linear_regression(*zip(*points)).slope for points in groups.values()]
    check(len(coef) == 9 and min(coef) > 0, "G1 association")
    x = stat.mean(coef)
    radius = 2.3060041352*stat.stdev(coef)/3  # t(.975), 8 degrees of freedom
    check([round(v, 2) for v in (x, x-radius, x+radius)] == [4.64, 3.60, 5.69],
          "G1 interval")
    print("RPE1: 5,525 tangent tracks. Mean within-acquisition G1 coefficient "
          f"{x:.2f} (95% t interval {x-radius:.2f} to {x+radius:.2f}).")
    rows = read(root / "rpe1-destructive/results/prospective-predictions.csv")
    trial = defaultdict(dict)
    for r in rows:
        if r["origin"] == "6" and r["n"] == "50":
            check(int(r["trials"]) == 5000, "untreated trials")
            trial[r["schedule"]][r["acquisition"]] = int(r["obs_kept_excl_both"])/5000
    expected = {"equal": 0., "shifted": .0036, "planned": .7824,
                "window-early": .5552, "window-late": .8060}
    for name, expected_median in expected.items():
        check(len(trial[name]) == 9 and stat.median(trial[name].values()) ==
              expected_median, "untreated median " + name)
    print("Untreated, 50 per visit: joint successes by schedule (medians)", expected)
    for name in ("equal", "shifted", "window-early", "window-late"):
        diff = [v-trial[name][a] for a, v in trial["planned"].items()]
        n = sum(d != 0 for d in diff)
        small = min(sum(d > 0 for d in diff), sum(d < 0 for d in diff))
        p = min(1, 2*sum(math.comb(n, j) for j in range(small+1))/2**n)
        check(p == (.00390625 if name in ("equal", "shifted") else .2890625),
              name + " sign test")
        print(f"  planned vs {name}: {n} non-ties, two-sided sign test P={p:.8f}")


def treated(root):
    base = root / "drug-robustness/results"
    rows = read(base / "plr-bootstrap.csv")
    successes = {r["design"]: round(float(r["both_excluded"])*2000)
                 for r in rows if r["n"] == "24"}
    check(successes["PPS, treated weights"] == 1959 and
          successes["Unweighted window"] == 1671 and
          successes["Unweighted window, mirrored"] == 4, "treated counts")
    print("Treated RPE1, 24 per visit: joint successes out of 2,000", successes)
    rows = read(base / "cohort-bootstrap-plr.csv")
    diffs = [round(1000*float(r["pps_treated_weights_both"])) -
             round(1000*float(r["unweighted_window_both"])) for r in rows if r["n"]=="24"]
    check(len(diffs) == 200 and sum(d>0 for d in diffs) == 189 and
          stat.median(diffs) == 92.5, "cohort comparisons")
    print("Treated bootstrap: 189/200 positive gains. Median gain: 9.25 percentage points.")


def fixed(root):
    base = root / "extended-analyses/fixed-budget"
    rows = read(base / "rpe-folds.csv")
    scores = defaultdict(dict)
    for r in rows:
        if (r["split"], r["budget"], r["start_min"], r["shape"]) == ("acquisition", "150", "30", "0"):
            scores[r["rule"]][r["acquisition"]] = float(r["joint"])
    joint = scores["Joint forecast"]
    check(len(joint) == 9 and stat.median(joint.values()) == .9812 and
          min(joint.values()) == .892 and max(joint.values()) == 1., "fixed-budget joint")
    print("Untreated, 150 total: median joint success 98.12%, range 89.20 to 100%.")
    for label, target in (("Late quarter, middle-heavy", 1.04), ("Weighted window, joint", .12)):
        diffs = [v-scores[label][a] for a, v in joint.items()]
        check(math.isclose(stat.median(diffs)*100, target), label)
        print(f"  median paired gain over {label}: {target:.2f} percentage points")
    rows = read(base / "scn-designs.csv")
    a = {r["rule"]:float(r["named_and_localized_4"]) for r in rows if r["budget"] == "600"}
    check(a["Combined forecast, equal counts"] == .826 and
          a["Broad-band PPS, equal counts"] == .510 and a["Combined analytic PPS"] == .747,
          "SCN joint endpoints")
    print("SCN, 600 total: simultaneous named and localization success 82.6%, 51.0%, 74.7%.")
    rows = read(base / "liver-folds.csv")
    scores = defaultdict(dict)
    for r in rows:
        if r["budget"] == "300":
            scores[r["rule"]][r["fold"]] = float(r["joint_exclude_distant"])
    tv = scores["Distant forecast"]
    baseline = scores["Equal-count PPS"]
    delta = [v-baseline[j] for j,v in tv.items()]
    check(len(delta) == 36 and sum(d>0 for d in delta) == 35 and
          round(100*stat.mean(delta), 2) == 5.42, "liver 300")
    print("Liver, 300 total: 35/36 positive gains across overlapping training splits, "
          f"mean {100*stat.mean(delta):.2f} percentage points.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reproduction", type=Path, nargs="?")
    args = parser.parse_args()
    root = args.reproduction
    if root is None:
        here = Path(__file__).resolve().parent
        root = next((p for parent in (here, *here.parents[:2])
                     for p in (parent, parent/"reproduction")
                     if (p/"design-survey/results/arms.csv").exists()), None)
    if root is None:
        parser.error("Specify the path to reproduction/ in the repository.")
    for test in (survey, untreated, treated, fixed):
        test(root)
