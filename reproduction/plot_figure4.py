"""Assemble Fig. 4 from the archived tables of the four-visit benchmark.

Panels a and b read resolution-theory/mechanism-curves.csv; panel c reads the
performance and schedule tables in schedule-benchmark/results/. No simulation is
repeated here. All text is typeset by XeLaTeX through the pgf backend (figstyle.apply_latex).

Run from the paper directory:  python plot_figure4.py
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt

PAPER = Path(__file__).resolve().parent
for folder in ("resolution-theory", "schedule-benchmark"):
    sys.path.insert(0, str(PAPER / folder))

import figstyle as fs
import benchmark
import plot_mechanism as mechanism


def main(target):
    fs.apply_latex()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 122 * fs.MM))
    left = fs.place(fig, 13.0, 9.5, 74.0, 36.0)
    right = fs.place(fig, 104.0, 9.5, 73.0, 36.0)
    mechanism.draw(left, right, mechanism.read_curves())
    fs.panel(left, "a", "Competing rates", dx=-30, dy=12)
    fs.panel(right, "b", "Departure from constant rotation", dx=-30, dy=12)

    results = PAPER / "schedule-benchmark" / "results"
    numeric = ("remote_rate", "wilson_low", "wilson_high")
    aggregate = [dict(damping=float(r["damping"]), cells_per_visit=int(r["cells_per_visit"]),
                      rule=r["rule"], **{k: float(r[k]) for k in numeric})
                 for r in benchmark.load_rows(results / "performance.csv")]
    selections = {r["rule"]: dict(first_tick=int(r["first_tick"]), second_tick=int(r["second_tick"]))
                  for r in benchmark.load_rows(results / "selected-schedules.csv")}
    if tuple(selections) != benchmark.RULES:
        raise ValueError("The saved schedule table does not list the expected rules.")
    axes = [fs.place(fig, 13.0 + 57.0 * i, 66.5, 50.0, 31.0) for i in range(3)]
    handles = benchmark.draw_panels(axes, aggregate, selections)
    # Legend order: the four schedules of panels a and b first, then the other rules.
    handles = [handles[i] for i in (0, 2, 4, 3, 1, 5, 6)]
    axes[0].set_ylabel(r"Rate errors $\geq\pi/2$ (%)")
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fs.panel(axes[0], "c", "Observed large errors", dx=-30, dy=17)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .004), ncols=2, columnspacing=2.0)
    target.parent.mkdir(parents=True, exist_ok=True)
    fs.save(fig, target, "Timing perturbations and rival-rate resolution in the four-visit benchmark")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PAPER / "figures" / "main-04-timing.pdf")
    main(parser.parse_args().output)
