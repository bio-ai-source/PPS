"""Shared budget grid and planning rules for the two replay studies."""
from itertools import product
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
sys.path.insert(0, str(PAPER.parent / "src"))
from ppsdesign import forecast_joint_success, geometry_scores, pilot_arc_draws


def menu(triples, budget):
    if budget % 15:
        raise ValueError("For this benchmark the budget must be divisible by 15.")
    shares = [(a, b, 15-a-b) for a, b in product(range(3, 10), repeat=2) if 15-a-b >= 3]
    triples = np.asarray(triples, dtype=int)
    return (np.repeat(triples, len(shares), axis=0),
            np.tile(np.asarray(shares), (len(triples), 1)) * (budget//15))


def best(score, mask=None, tie=None):
    idx = np.arange(len(score)) if mask is None else np.flatnonzero(mask)
    top = idx[np.isclose(score[idx], score[idx].max(), atol=1e-13, rtol=1e-12)]
    if tie is not None:
        top = top[np.isclose(tie[top], tie[top].max(), atol=1e-13, rtol=1e-12)]
    return int(top[0])


def choose(power, scores, counts, restricted):
    pps, window, fisher = scores
    equal = np.ptp(counts, axis=1) == 0
    return {"Joint forecast": best(power, tie=pps),
            "Forecast, equal counts": best(power, equal, pps),
            "Forecast, restricted times": best(power, restricted, pps),
            "Forecast, first tie": best(power),
            "Analytic PPS, joint": best(pps),
            "Weighted window, joint": best(window),
            "Local Fisher, joint": best(fisher)}


def serialize(values):
    return " ".join(f"{x:g}" for x in values)


def paired_row(left, right):
    wins = np.count_nonzero(left & ~right)
    losses = np.count_nonzero(right & ~left)
    diff = left.astype(float) - right
    return dict(left_only=wins, right_only=losses, difference=diff.mean(),
                conditional_mcse=diff.std(ddof=1)/np.sqrt(len(diff)))
