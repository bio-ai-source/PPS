"""Fig. 8 (destructive single-cell sequencing): recomposes panels drawn by seq-circadian/figures.py
(mouse SCN and fly clock neurons, known rate) and seq-rpe1/figures.py (RPE1-FUCCI cells sequenced
with their FUCCI readout).

    python figures-main/plot_fig8_sequencing.py
"""
import importlib.util
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER))
import figstyle as fs  # noqa: E402

LOCAL = ("common", "seqcommon", "figures")  # module names used inside the analysis folders


def load_figures(folder, alias):
    """Import <folder>/figures.py under a unique name, with its own local helper modules."""
    for name in LOCAL:
        sys.modules.pop(name, None)
    sys.path.insert(0, str(folder))
    try:
        spec = importlib.util.spec_from_file_location(alias, folder / "figures.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(folder))
        for name in LOCAL:
            sys.modules.pop(name, None)
    return module


SHORT_SCHEDULES = {"PPS max–min, 3 (14, 18, 54)": "PPS, CT14, 18, 54", "Best equal spacing, 3 (20 h)": "Equal 20 h, mean",
                   "Twice daily, 4 (12 h)": "Twice daily, 4", "Daily, 2 (24 h)": "Daily, 2"}


def relegend(ax, loc, rename=None):
    """Redraw a panel's legend at another place, optionally with shorter labels."""
    handles, labels = ax.get_legend_handles_labels()
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    labels = [rename.get(label, label) for label in labels] if rename else labels
    ax.legend(handles, labels, loc=loc, frameon=False, handlelength=1.4, fontsize=fs.SMALL_SIZE - .4,
              borderaxespad=.2)


def main():
    circadian = load_figures(PAPER / "seq-circadian", "circadian_figures")
    rpe1 = load_figures(PAPER / "seq-rpe1", "seq_rpe1_figures")
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 124 * fs.MM))
    top = [fs.place(fig, 14, 9, 33, 40), fs.place(fig, 60, 9, 33, 40),
           fs.place(fig, 106, 9, 30, 40), fs.place(fig, 150, 9, 29, 40)]
    bottom = [fs.place(fig, 14, 70, 40, 42), fs.place(fig, 75, 70, 42, 42), fs.place(fig, 133, 70, 46, 42)]
    circadian.panel_angles(top[0])
    relegend(top[0], loc="lower right")
    circadian.panel_schedules(top[1])
    relegend(top[1], loc="upper left", rename=SHORT_SCHEDULES)
    circadian.panel_calibration(top[2])
    circadian.panel_offsets(top[3])
    art = rpe1.panel_plane(bottom[0])
    cax = fs.place(fig, 50, 72, 1.6, 15)
    bar = fig.colorbar(art, cax=cax, ticks=[1, 150, 300])
    bar.ax.tick_params(labelsize=fs.SMALL_SIZE - .5, length=1.5)
    bar.ax.set_ylabel("FUCCI order", fontsize=fs.SMALL_SIZE - .5)
    bar.ax.yaxis.set_label_position("left")
    rpe1.panel_information(bottom[1])
    rpe1.panel_cells(bottom[2])
    titles = ["Mouse SCN, known rate", "Destructive replays", "Pilot predictions", "Replicate fly plates"]
    for ax, letter, title in zip(top, "abcd", titles):
        fs.panel(ax, letter, title, dx=-24)
    for ax, letter, title in zip(bottom, "efg", ["RPE1, transcriptome-only plane", "Information per cell",
                                                 "Cycle-matched emulation, 0.5–6.5 h"]):
        fs.panel(ax, letter, title, dx=-24)
    out = HERE / "fig8-sequencing.pdf"
    fs.save(fig, out, "Destructive single-cell sequencing time courses")
    fig.savefig(HERE / "fig8-sequencing.png", dpi=300)
    print("wrote", out)


if __name__ == "__main__":
    main()
