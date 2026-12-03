"""Verify the 20 core Gaussian numerical outputs against the supplied source tables."""

import argparse
import csv
import gzip
import json
from itertools import zip_longest
from math import isclose
from pathlib import Path

PAPER = Path(__file__).resolve().parent


def close_enough(expected, observed):
    if expected == observed:
        return True
    if isinstance(expected, bool) or isinstance(observed, bool):
        return False
    try:
        a, b = float(expected), float(observed)
    except (ValueError, TypeError):
        return False
    return isclose(a, b, abs_tol=1e-10, rel_tol=1e-10)


def check_json(expected, observed, location):
    if isinstance(expected, dict):
        if not isinstance(observed, dict) or expected.keys() != observed.keys():
            raise ValueError(f"Different JSON keys at {location}")
        for key in expected:
            check_json(expected[key], observed[key], f"{location}.{key}")
    elif isinstance(expected, list):
        if not isinstance(observed, list) or len(expected) != len(observed):
            raise ValueError(f"Different JSON array lengths at {location}")
        for i, (a, b) in enumerate(zip(expected, observed)):
            check_json(a, b, f"{location}[{i}]")
    elif not close_enough(expected, observed):
        raise ValueError(f"{location}: expected {expected}, found {observed}")


def check_result(original, result):
    if original.suffix == ".json":
        check_json(json.loads(original.read_text()), json.loads(result.read_text()), result)
        return
    opener = gzip.open if original.suffix == ".gz" else open
    with opener(original, "rt", newline="", encoding="utf-8") as a, opener(result, "rt", newline="", encoding="utf-8") as b:
        for i, (left, right) in enumerate(zip_longest(csv.reader(a), csv.reader(b)), start=1):
            if left is None or right is None or len(left) != len(right):
                raise ValueError(f"{result}:{i}: different CSV dimensions")
            for j, (expected, observed) in enumerate(zip(left, right), start=1):
                if not close_enough(expected, observed):
                    raise ValueError(f"{result}:{i}:{j}: expected {expected}, found {observed}")


def run(results):
    comparisons = [(PAPER / "source-data/free-eigenvalues.csv", results / "free-eigenvalues.csv")]
    groups = [
        ("source-data", "figure-2-*.csv", "figure2/source-data"),
        ("source-data", "figure-3-*.csv", "figure3/source-data"),
        ("example-outputs", "*.csv", "example"), ("example-outputs", "*.json", "example"),
        ("schedule-benchmark/results", "*.csv", "schedule"),
        ("schedule-benchmark/results", "*.csv.gz", "schedule"),
        ("estimator-benchmark/results", "*.csv", "estimator"),
    ]
    for source, pattern, checked in groups:
        originals = sorted((PAPER / source).glob(pattern))
        if not originals:
            raise FileNotFoundError(f"No files match {source}/{pattern}")
        comparisons.extend((p, results / checked / p.name) for p in originals)
    for original, result in comparisons:
        check_result(original, result)
    print(f"Verified {len(comparisons)} complete CSV/JSON outputs against the supplied core results.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Output root used in the commands in README.md")
    options = parser.parse_args()
    run(options.results)
