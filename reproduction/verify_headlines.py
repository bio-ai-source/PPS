"""Recover the two abstract comparisons from integer replay outcomes in Source Data."""

import csv
from math import isclose
from pathlib import Path
from statistics import median


PAPER = Path(__file__).resolve().parent


def main():
    with (PAPER / "rpe1-destructive/results/calibrated-summary.csv").open(encoding="utf-8", newline="") as f:
        subset = [r for r in csv.DictReader(f) if r["n"] == "50" and r["origin"] == "6"
                  and r["protocol"] == "destructive" and r["setting"] == "parallel wells"
                  and r["data"] == "observed" and r["arcs"] == "wald" and r["tolerance"] == "declared"]
    for schedule, expected in (("planned", .8134), ("equal", 0.)):
        rows = [r for r in subset if r["schedule"] == schedule]
        if len(rows) != 9 or len({r["population"] for r in rows}) != 9:
            raise ValueError(f"{schedule}: expected nine distinct acquisitions")
        value = median(int(r["kept_excl_both"]) / int(r["trials"]) for r in rows)
        if not isclose(value, expected, abs_tol=1e-12):
            raise ValueError(f"{schedule}: median {value} differs from {expected}")
        print(f"RPE1, {schedule}: {value:.1%} median joint success (50 cells/visit)")

    with (PAPER / "seq-circadian/results/scn_budget_tolerance.csv").open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["n_each"] == "200"]
    for regime, reference in (("common_zero", (.939, .830)), ("common_pps_pilot", (.888, .754))):
        row, = [r for r in rows if r["tolerance_regime"] == regime]
        counts = [int(row[k]) for k in ("both_success", "pps_only", "normalized_only", "neither_success")]
        n = int(row["paired_replays"])
        if sum(counts) != n or row["pps_tolerance_deg"] != row["normalized_tolerance_deg"]:
            raise ValueError(f"{regime}: inconsistent pairing or tolerance")
        scores = [(counts[0] + count) / n for count in counts[1:3]]
        if not all(isclose(x, y, abs_tol=1e-12) for x, y in zip(scores, reference)):
            raise ValueError(f"{regime}: {scores} differ from {reference}")
        print(f"SCN, {regime}: PPS {scores[0]:.1%}, normalized window {scores[1]:.1%} ({n} matched replays)")


if __name__ == "__main__":
    main()
