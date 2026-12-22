"""Reproduce the certified allocations of Supplementary Note 8 from Source-Data.xlsx.

Usage: python verify_allocation.py path/to/Source-Data.xlsx
Dependencies: openpyxl, mpmath. No fitted solver or Monte Carlo is required.
"""
import argparse
from decimal import Decimal
from pathlib import Path

from mpmath import iv
from openpyxl import load_workbook

iv.dps = 40
N = 72
SHEET = "Fig2f information"
PAIRS = [(4, (0, 12), ("0.5384074", "0.8426846")),
         (5, (2, 13), ("0.42113019", "0.90700018"))]


def weight_interval(x):
    # An enclosure wider than the conversion error of the worksheet decimal
    # to openpyxl's float, including weights below one.
    centre = Decimal(str(x))
    eps = Decimal("1e-13") * max(Decimal(1), abs(centre))
    return iv.mpf([str(centre - eps), str(centre + eps)])


def evaluate(weights, phases, occupied):
    """PPS per allocated cell. occupied maps zero-based grid indices to counts."""
    assert sum(occupied.values()) == N
    total = sum(n * weights[i] for i, n in occupied.items())
    x = sum(n * weights[i] * phases[i][0] for i, n in occupied.items())
    y = sum(n * weights[i] * phases[i][1] for i, n in occupied.items())
    return (total - iv.sqrt(x**2 + y**2)) / (2 * N)


def find_unique(values):
    winner = max(range(len(values)), key=lambda i: float(values[i].a))
    assert all(values[winner].a > val.b for j, val in enumerate(values) if j != winner)
    return winner


def show(x):
    return f"[{float(x.a):.10f}, {float(x.b):.10f}]"


def run(path):
    book = load_workbook(path, read_only=True, data_only=True)
    rows = list(book[SHEET].iter_rows(min_row=4, max_row=76, values_only=True))
    assert all(r[0] == "drug" and r[1] == i + 6 for i, r in enumerate(rows))
    phases = [(iv.cos(iv.pi*i/18), iv.sin(iv.pi*i/18)) for i in range(len(rows))]
    for column, pair, u_decimal in PAIRS:
        weights = [weight_interval(r[column]) for r in rows]
        u = [iv.mpf(v) for v in u_decimal]
        assert (u[0]**2 + u[1]**2).b < 1
        dual = [w * (1 - u[0]*a[0] - u[1]*a[1]) / 2
                for w, a in zip(weights, phases)]
        U = max(v.b for v in dual)
        outside = max(v.b for i, v in enumerate(dual) if i not in pair)
        outside_upper = ((N - 1) * U + outside) / N
        scores = [evaluate(weights, phases, {pair[0]: k, pair[1]: N-k})
                  for k in range(N + 1)]
        first_count = find_unique(scores)
        best = scores[first_count]
        assert best.a > outside_upper.b
        comparator = evaluate(weights, phases, {0: 24, 10: 24, 12: 24})
        print("column", column+1, "rows", [4+i for i in pair],
              "counts", (first_count, N-first_count))
        print("best score", show(best), "global continuous upper", show(U))
        print("outside-support upper", show(outside_upper),
              "equal-allocation score", show(comparator))
        print("relative gain (%)", show(100*(best/comparator - 1)))

        if column == 4:
            triples = [(i,j,N-i-j) for i in range(16,N-31)
                       for j in range(16, N-i-15)]
            candidates = [evaluate(weights, phases, dict(zip((0,10,12), n)))
                          for n in triples]
            best_triple = find_unique(candidates)
            print("original visits, floor 16", triples[best_triple],
                  "score", show(candidates[best_triple]))
            print("relative gain (%)", show(100*(candidates[best_triple]/comparator-1)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    run(parser.parse_args().workbook)
