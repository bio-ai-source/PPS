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

LOCAL = ("common", "seqcommon", "figures")


def load_figures(folder, alias):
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


SHORT_SCHEDULES = {
    "PPS max–min, 3 (14, 18, 54)": "PPS",
    "Equal spacing, 3 (20 h)": "20-h (K=3)",
    "Twice daily, 4 (12 h)": "12-h (K=4)",
    "Daily, 2 (24 h)": "24-h (K=2)",
    "PPS, pilot prediction": "PPS, predicted",
}


def relegend(ax, loc, rename=None):
    handles, labels = ax.get_legend_handles_labels()
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    labels = [rename.get(label, label) for label in labels] if rename else labels
    ax.legend(handles, labels, loc=loc, frameon=False, handlelength=1.3, fontsize=6.0,
              borderaxespad=.12, labelspacing=.2)


def main():
    circadian = load_figures(PAPER / "seq-circadian", "circadian_figures")
    rpe1 = load_figures(PAPER / "seq-rpe1", "seq_rpe1_figures")
    fs.apply()
    fig = plt.figure(figsize=(fs.FULL_WIDTH, 126 * fs.MM))
    top = [
        fs.place(fig, 13.5, 9.5, 31.5, 40),
        fs.place(fig, 58.0, 9.5, 31.5, 40),
        fs.place(fig, 102.5, 9.5, 30.0, 40),
        fs.place(fig, 146.0, 9.5, 31.5, 40),
    ]
    bottom = [
        fs.place(fig, 13.5, 71.0, 38.0, 43),
        fs.place(fig, 76.0, 71.0, 40.5, 43),
        fs.place(fig, 132.5, 71.0, 45.0, 43),
    ]
    circadian.panel_angles(top[0])
    relegend(top[0], loc="upper left")
    circadian.panel_schedules(top[1])
    relegend(top[1], loc="upper left", rename=SHORT_SCHEDULES)
    circadian.panel_calibration(top[2])
    circadian.panel_offsets(top[3])

    art = rpe1.panel_plane(bottom[0])
    cax = fs.place(fig, 53.5, 74.0, 2.0, 22.0)
    bar = fig.colorbar(art, cax=cax, ticks=[1, 150, 300])
    bar.ax.tick_params(labelsize=6.1, length=1.8, pad=1.8)
    bar.set_label("FUCCI order", fontsize=6.2, labelpad=2.5)
    bar.outline.set_linewidth(0.45)

    rpe1.panel_information(bottom[1])
    rpe1.panel_cells(bottom[2])

    titles = ["Mouse SCN clock", "Destructive replays", "Pilot predictions", r"$\mathit{Drosophila}$ dispersion"]
    for ax, letter, title in zip(top, "abcd", titles):
        fs.panel(ax, letter, title, dx=-23)
    for ax, letter, title in zip(bottom, "efg", ["RPE1 RNA-only plane", "Angular information per cell",
                                                 "Cycle-matched replays (0.5–6.5 h)"]):
        fs.panel(ax, letter, title, dx=-24)
    out = HERE / "fig8-sequencing.pdf"
    fs.save(fig, out, "Destructive single-cell sequencing time courses")
    plt.close(fig)


if __name__ == "__main__":
    main()
