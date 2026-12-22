"""Shared style for supplementary figures and legacy workbook plots.
See publication/style.py for the article figures.
"""
from pathlib import Path

import matplotlib as mpl

MM = 1 / 25.4                 # inches per millimetre
FULL_WIDTH = 180 * MM         # two-column artwork width

INK = "#1B2128"               # primary text and axis spines
SLATE = "#444E59"             # neutral baseline / equal-spacing schedules
MUTED = "#6F7D8A"             # reference lines and secondary annotations
FAINT = "#C6CFD8"             # background trajectories and subtle separators
GRID = "#EAEFF3"              # subtle interior gridlines
WASH = "#EFF4F8"              # soft cool tint for bands and highlights
WARM_WASH = "#FBEFE9"         # soft warm tint for overlap / warning zones

# Refined colorblind-safe editorial palette (semantic consistency across all figures)
BLUE = "#1565A8"              # signature PPS / information-weighted designs
VERMILLION = "#D15329"        # aliased / shifted / unweighted / drug-treated
GREEN = "#1B9474"             # band-targeted / historical / curvature-corrected
PURPLE = "#8E579B"            # secondary comparator / early quarter turn
ORANGE = "#DF951D"            # warm amber / late quarter turn / covariance axis
SKY = "#48A2D6"               # cerulean sky / secondary curve

LABEL_SIZE = 8.5              # bold lowercase panel letters
TITLE_SIZE = 7.2              # crisp panel titles
BASE_SIZE = 7.0
SMALL_SIZE = 6.8
SCRIPT_SCALE = 0.8


def apply():
    """Set Matplotlib defaults shared by every figure."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "sans", "mathtext.it": "sans:italic", "mathtext.bf": "sans:bold",
        "mathtext.cal": "cmsy10", "mathtext.fallback": "stixsans",
        "font.size": BASE_SIZE,
        "axes.labelsize": BASE_SIZE, "axes.titlesize": TITLE_SIZE,
        "xtick.labelsize": SMALL_SIZE, "ytick.labelsize": SMALL_SIZE,
        "legend.fontsize": SMALL_SIZE, "legend.title_fontsize": SMALL_SIZE,
        "figure.titlesize": BASE_SIZE,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.linewidth": 0.65, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "xtick.minor.visible": False, "ytick.minor.visible": False,
        "axes.axisbelow": True,
        "axes.labelpad": 3.0, "axes.titlepad": 5.5,
        "xtick.major.width": 0.65, "ytick.major.width": 0.65,
        "xtick.minor.width": 0.45, "ytick.minor.width": 0.45,
        "xtick.major.size": 2.6, "ytick.major.size": 2.6,
        "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.major.pad": 2.4, "ytick.major.pad": 2.4,
        "xtick.direction": "out", "ytick.direction": "out",
        "lines.linewidth": 1.25, "lines.markersize": 4.0,
        "lines.solid_capstyle": "round", "lines.dash_capstyle": "butt",
        "legend.frameon": False, "legend.handlelength": 2.0, "legend.handletextpad": 0.45,
        "legend.borderaxespad": 0.25, "legend.labelspacing": 0.32, "legend.columnspacing": 1.3,
        "figure.dpi": 150, "savefig.dpi": 300,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "axes.facecolor": "white",
    })
    try:
        from matplotlib import _mathtext
        _mathtext.SHRINK_FACTOR = SCRIPT_SCALE
    except (ImportError, AttributeError):
        pass


def style_grid(ax, axis="y"):
    """Keep plot backgrounds clean and grid-free."""
    ax.grid(False)
    ax.set_axisbelow(True)


def _sans_face(weight, style):
    """File of the sans-serif face that Matplotlib selects for the given weight and style."""
    from matplotlib.font_manager import FontProperties, findfont
    return Path(findfont(FontProperties(family="sans-serif", weight=weight, style=style)))


MATH_FONTS = (
    r"\DeclareFontFamily{OML}{lmm}{\skewchar\font127 }",
    r"\DeclareFontShape{OML}{lmm}{m}{it}{<->lmmi10}{}",
    r"\DeclareFontShape{OML}{lmm}{b}{it}{<->lmmib10}{}",
    r"\DeclareFontFamily{OMS}{lmsy}{\skewchar\font48 }",
    r"\DeclareFontShape{OMS}{lmsy}{m}{n}{<->lmsy10}{}",
    r"\DeclareFontShape{OMS}{lmsy}{b}{n}{<->lmbsy10}{}",
    r"\DeclareFontFamily{OT1}{lmr}{}",
    r"\DeclareFontShape{OT1}{lmr}{m}{n}{<->rm-lmr10}{}",
    r"\DeclareFontShape{OT1}{lmr}{m}{it}{<->rm-lmri10}{}",
    r"\DeclareFontShape{OT1}{lmr}{bx}{n}{<->rm-lmbx10}{}",
    r"\DeclareFontFamily{OMX}{lmex}{}",
    r"\DeclareFontShape{OMX}{lmex}{m}{n}{<->lmex10}{}",
)


def apply_latex():
    """Set the shared style and let XeLaTeX typeset all text (pgf backend)."""
    apply()
    faces = [_sans_face(weight, style) for weight, style in
             (("normal", "normal"), ("bold", "normal"), ("normal", "italic"), ("bold", "italic"))]
    folder = faces[0].parent
    if any(face.parent != folder for face in faces):
        raise RuntimeError(f"The sans-serif faces are not in one folder: {faces}")
    sizes = [size / 10 for size in range(50, 101)]
    mpl.rcParams.update({
        "pgf.texsystem": "xelatex",
        "pgf.rcfonts": False,
        "pgf.preamble": "\n".join([
            r"\usepackage{amsmath,amssymb}",
            r"\usepackage{lmodern}",
            *MATH_FONTS,
            r"\usepackage[no-math]{fontspec}",
            rf"\setsansfont{{{faces[0].name}}}[Path=\detokenize{{{folder.as_posix()}/}},"
            rf"BoldFont={faces[1].name},ItalicFont={faces[2].name},BoldItalicFont={faces[3].name}]",
            r"\DeclareMathAlphabet{\mathsf}{TU}{\sfdefault}{m}{n}",
            r"\def\mathdefault#1{\mathsf{#1}}",
            r"\everymath{}",
            r"\pagestyle{empty}",
            r"\frenchspacing",
            *(rf"\DeclareMathSizes{{{s:g}}}{{{s:g}}}{{{max(5, .7 * s):g}}}{{{max(5, .5 * s):g}}}"
              for s in sizes),
        ]),
    })


def panel(ax, letter, title="", *, dx=-24.0, dy=7.0):
    """Label a panel with a bold lower-case letter and an optional short title."""
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(dx, dy),
                textcoords="offset points", ha="left", va="baseline",
                fontsize=LABEL_SIZE, fontweight="bold", color=INK, annotation_clip=False)
    if title:
        ax.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(0, dy),
                    textcoords="offset points", ha="left", va="baseline",
                    fontsize=TITLE_SIZE, fontweight="medium", color=INK, annotation_clip=False)


def place(fig, left, top, width, height, **kwargs):
    """Add axes at a position given in millimetres from the top-left corner."""
    fig_w, fig_h = fig.get_size_inches() / MM
    return fig.add_axes([left / fig_w, 1 - (top + height) / fig_h, width / fig_w, height / fig_h], **kwargs)


def save(fig, target, title):
    """Write a vector PDF with reproducible metadata."""
    fig.savefig(target, metadata={"Title": title, "CreationDate": None, "ModDate": None})
