"""Reconstruct every reported Monte Carlo rate and paired contrast from saved fits."""
import csv
import gzip
from pathlib import Path

import numpy as np


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main(results):
    errors = {}
    truths = {}
    with gzip.open(results / "trials.csv.gz", "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            d, a, b, f = (row[k] for k in ("true_damping", "first_tick", "second_tick", "fit_damping"))
            replicate = int(row["replicate"])
            truth = float(row["truth"])
            assert truths.setdefault((d, replicate), truth) == truth
            group = errors.setdefault((d, a, b, f), [])
            assert len(group) == replicate
            group.append(float(row["fitted_rate"]) - truth)
    errors = {k: np.array(v) for k, v in errors.items()}
    flags = {k: (abs(v) >= np.pi / 2).astype(int) for k, v in errors.items()}
    perf = read(results / "performance.csv")
    assert len(perf) == len(errors)
    for row in perf:
        k = tuple(row[s] for s in ("true_damping", "first_tick", "second_tick", "fit_damping"))
        assert len(errors[k]) == int(row["trials"])
        assert flags[k].sum() == int(row["remote_errors"])
        assert np.isclose(np.mean(errors[k]**2), float(row["mse"]))
    for row in read(results / "paired-contrasts.csv"):
        def side(s):
            return tuple(row[c] for c in ("true_damping", s+"_first_tick", s+"_second_tick", s+"_fit"))
        delta = flags[side("left")] - flags[side("right")]
        assert (delta == 1).sum() == int(row["left_only_errors"])
        assert (delta == -1).sum() == int(row["right_only_errors"])
        assert np.isclose(delta.mean(), float(row["risk_difference"]))
        assert np.isclose(delta.std(ddof=1)/np.sqrt(len(delta)), float(row["paired_mcse"]))
    print(f"Verified {len(truths)} generating experiments and {sum(map(len, errors.values()))} fitted rates.")


if __name__ == "__main__":
    main(Path(__file__).resolve().parent / "results")
