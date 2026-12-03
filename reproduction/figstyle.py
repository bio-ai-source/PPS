"""Shared style for the manuscript figures.

All figure scripts import this module so that the main and supplementary figures
use one typeface, one set of line weights and one colour assignment. Widths follow
the two-column format (180 mm); text is 7 pt and panel labels are 8 pt bold.

The six hues are the blue, vermillion, bluish green, reddish purple, orange and sky
blue of the Okabe-Ito set. With the dark neutral they remain distinguishable under
simulated protanopia and deuteranopia; every series is also identified by line
pattern or marker shape, so no comparison depends on hue alone.

Figures whose formulas must be typeset as in the manuscript call `apply_latex`
instead of `apply` (see there).
"""
from pathlib import Path

import matplotlib as mpl

MM = 1 / 25.4                 # inches per millimetre
FULL_WIDTH = 180 * MM         # two-column figure width

INK = "#1f2328"               # text and axes
SLATE = "#3b4249"             # neutral series: regular or equally spaced schedules
MUTED = "#6e7781"             # reference lines and secondary annotation
FAINT = "#b6bec7"             # background marks
WASH = "#eef1f4"              # light fills
BLUE = "#0072B2"              # well-separated or PPS-selected schedules
VERMILLION = "#D55E00"        # rival rates, near-aliased schedules
GREEN = "#009E73"
PURPLE = "#CC79A7"
ORANGE = "#E69F00"
SKY = "#56B4E9"

LABEL_SIZE = 8                # bold panel letters
TITLE_SIZE = 7.2              # panel titles
BASE_SIZE = 7
SMALL_SIZE = 6.3
SCRIPT_SCALE = 0.85           # sub- and superscripts relative to their base (5.4 pt at 6.3 pt)


def apply():
    """Set the Matplotlib defaults shared by every figure."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "sans", "mathtext.it": "sans:italic", "mathtext.bf": "sans:bold",
        "mathtext.cal": "cmsy10", "mathtext.fallback": "stixsans",
        "font.size": BASE_SIZE,
        "axes.labelsize": BASE_SIZE, "axes.titlesize": TITLE_SIZE,
        "xtick.labelsize": SMALL_SIZE + .2, "ytick.labelsize": SMALL_SIZE + .2,
        "legend.fontsize": SMALL_SIZE + .2,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "axes.axisbelow": True,
        "axes.labelpad": 2.5, "axes.titlepad": 5,
        "xtick.major.width": .6, "ytick.major.width": .6,
        "xtick.minor.width": .45, "ytick.minor.width": .45,
        "xtick.major.size": 2.6, "ytick.major.size": 2.6,
        "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.major.pad": 2.2, "ytick.major.pad": 2.2,
        "xtick.direction": "out", "ytick.direction": "out",
        "lines.linewidth": 1.25, "lines.markersize": 3.6,
        "lines.solid_capstyle": "round", "lines.dash_capstyle": "butt",
        "legend.frameon": False, "legend.handlelength": 2.2, "legend.handletextpad": .5,
        "legend.borderaxespad": .2, "legend.labelspacing": .35, "legend.columnspacing": 1.4,
        "figure.dpi": 150, "savefig.dpi": 300,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })
    # Matplotlib sets sub- and superscripts at 70% of the base size, which is below
    # 5 pt for 6-7 pt text. The factor is a module constant without a public setting.
    try:
        from matplotlib import _mathtext
        _mathtext.SHRINK_FACTOR = SCRIPT_SCALE
    except (ImportError, AttributeError):
        pass


def _sans_face(weight, style):
    """File of the sans-serif face that Matplotlib selects for the given weight and style."""
    from matplotlib.font_manager import FontProperties, findfont
    return Path(findfont(FontProperties(family="sans-serif", weight=weight, style=style)))


# Latin Modern math at the 10 pt design used by the manuscript (11 pt text), scaled to
# the figure sizes. LaTeX would otherwise switch to the 5-7 pt designs, which are up to
# 30% wider, and the big operators (lmex) would stay at 10 pt.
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
    r"""Set the shared style and let XeLaTeX typeset all text (pgf backend).

    Matplotlib's built-in mathtext sets formulas in the sans-serif text face and
    has no display style, so equations look like running text. Here the text keeps
    the sans-serif face of the other figures (the same font files, loaded by
    fontspec), and everything between $...$ is typeset by TeX with the Latin Modern
    math fonts and amsmath of the manuscript (preamble.tex). Inline formulas are in
    text style; write \displaystyle for a displayed formula. Sub- and superscripts
    are 70% of their base size but never smaller than 5 pt. Tick labels written by
    Matplotlib's formatters (\mathdefault) keep the text face.

    Select the pgf backend (matplotlib.use("pgf")) before creating the figure.
    Requires XeLaTeX with the fontspec, lmodern, amsmath and pgf packages.
    """
    apply()
    faces = [_sans_face(weight, style) for weight, style in
             (("normal", "normal"), ("bold", "normal"), ("normal", "italic"), ("bold", "italic"))]
    folder = faces[0].parent
    if any(face.parent != folder for face in faces):
        raise RuntimeError(f"The sans-serif faces are not in one folder: {faces}")
    sizes = [size / 10 for size in range(50, 101)]          # 5.0 to 10.0 pt in steps of 0.1 pt
    mpl.rcParams.update({
        "pgf.texsystem": "xelatex",
        "pgf.rcfonts": False,
        "pgf.preamble": "\n".join([
            r"\usepackage{amsmath,amssymb}",
            r"\usepackage{lmodern}",                     # math fonts of the manuscript
            *MATH_FONTS,
            r"\usepackage[no-math]{fontspec}",
            rf"\setsansfont{{{faces[0].name}}}[Path=\detokenize{{{folder.as_posix()}/}},"
            rf"BoldFont={faces[1].name},ItalicFont={faces[2].name},BoldItalicFont={faces[3].name}]",
            r"\DeclareMathAlphabet{\mathsf}{TU}{\sfdefault}{m}{n}",
            r"\def\mathdefault#1{\mathsf{#1}}",          # formatter output, e.g. 10^{2}, in the text face
            r"\everymath{}",                             # the pgf backend sets all math in display style
            r"\pagestyle{empty}",                        # no page number below the figure
            r"\frenchspacing",                           # one word space after a full stop, as elsewhere
            *(rf"\DeclareMathSizes{{{s:g}}}{{{s:g}}}{{{max(5, .7 * s):g}}}{{{max(5, .5 * s):g}}}"
              for s in sizes),
        ]),
    })


def panel(ax, letter, title="", *, dx=-24.0, dy=6.5):
    """Label a panel with a bold lower-case letter and an optional short title.

    The letter is placed ``dx`` points from the left spine and ``dy`` points above
    the axes; the title starts at the left spine on the same baseline.
    """
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(dx, dy),
                textcoords="offset points", ha="left", va="baseline",
                fontsize=LABEL_SIZE, fontweight="bold", color=INK, annotation_clip=False)
    if title:
        ax.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(0, dy),
                    textcoords="offset points", ha="left", va="baseline",
                    fontsize=TITLE_SIZE, color=INK, annotation_clip=False)


def place(fig, left, top, width, height, **kwargs):
    """Add axes at a position given in millimetres from the top-left corner."""
    fig_w, fig_h = fig.get_size_inches() / MM
    return fig.add_axes([left / fig_w, 1 - (top + height) / fig_h, width / fig_w, height / fig_h], **kwargs)


def save(fig, target, title):
    """Write a vector PDF with reproducible metadata.

    With the pgf backend (apply_latex) the PDF is written by XeLaTeX, which records
    the build date; set SOURCE_DATE_EPOCH to make the file byte-for-byte reproducible.
    """
    fig.savefig(target, metadata={"Title": title, "CreationDate": None, "ModDate": None})
