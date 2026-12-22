"""Relate the RPE1 replay outcomes to the angular tolerance required by the reference slope.

For every window and split of the 358-track cohort and every archive group and origin of
the 5,188-track cohort, compare the tolerance that the reference slope requires on the
three shifted visit axes with the frequency of retaining the reference and excluding the
upper rival. The two-family overlap threshold for the shifted schedule and a rate gap of
60 degrees per hour is 6.25 degrees.
"""

import csv
from pathlib import Path
from statistics import median

from scipy.stats import spearmanr

PAPER = Path(__file__).resolve().parents[1]
THRESHOLD = 6.25


def rows(relative):
    with (PAPER / relative).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def combinations():
    radius = {(r["cohort"], r["group"], int(r["origin_frame"])): float(r["radius_reference_deg"])
              for r in rows("source-data/rpe1-candidate-margins.csv")}
    out = []
    for r in rows("rpe1-windows/results/window-replay.csv"):
        if r["schedule"] == "shifted":
            key = ("test_split", r["reference_half"], int(r["start_frame"]))
            out.append((key, radius[key], 100 * int(r["keep_exclude_plus"]) / int(r["trials"])))
    for r in rows("rpe1-transfer/results/schedule-transfer.csv"):
        if r["schedule"] == "shifted":
            key = ("training_transfer", r["filename_prefix"], int(r["start_frame"]))
            out.append((key, radius[key],
                        100 * int(r["reference_kept_positive_alias_excluded"]) / int(r["trials"])))
    return out


def rank_correlation(table):
    return float(spearmanr([radius for _, radius, _ in table],
                           [success for _, _, success in table]).statistic)


def main():
    table = combinations()
    below = [success for _, radius, success in table if radius < THRESHOLD]
    above = [success for _, radius, success in table if radius >= THRESHOLD]
    assert len(table) == 42 and len(below) == 16 and len(above) == 26
    assert min(below) > max(above)
    overall = rank_correlation(table)
    within = [rank_correlation([row for row in table if row[0][0] == cohort])
              for cohort in ("test_split", "training_transfer")]
    assert round(overall, 2) == -0.91 and [round(value, 2) for value in within] == [-0.87, -0.66]
    assert round(median(below), 2) == 79.16 and round(median(above), 2) == 10.35
    print(f"{len(table)} combinations of window, split, archive group and origin.")
    print(f"Reference requires less than {THRESHOLD} degrees in {len(below)}: "
          f"upper rival excluded in {min(below):.2f}-{max(below):.2f}% of replays "
          f"(median {median(below):.2f}%).")
    print(f"Reference requires at least {THRESHOLD} degrees in {len(above)}: "
          f"upper rival excluded in {min(above):.2f}-{max(above):.2f}% of replays "
          f"(median {median(above):.2f}%).")
    print(f"Spearman rank correlation between required tolerance and exclusion frequency: "
          f"{overall:.2f} overall, {within[0]:.2f} in the 358-track cohort and "
          f"{within[1]:.2f} in the 5,188-track cohort.")


if __name__ == "__main__":
    main()
