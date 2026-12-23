"""Figure 2. Cell-cycle readouts in untreated and palbociclib-treated RPE1.

All cells in the FUCCI strips come directly from the two deposited test
archives. The inclusion criterion matches the 124-frame dense-axis analysis.
"""
import sys

from style import *
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Polygon
import matplotlib.patheffects as pe

sys.path.insert(0, str(ROOT / 'rpe1-biology'))
from common import ARCHIVES, _read_archive, complex_matrix, dense_axes

HEIGHT = 160
BIO = ROOT / 'rpe1-biology' / 'results'
UNTREATED, DRUG = BLUE, ORANGE
FAINT = '#A6BAC9'
GREY = '#EFF3F6'
GROUPS = [('0303 control', UNTREATED), ('drug', DRUG)]


def read(name):
    return pd.read_csv(BIO / (name + '.csv'), dtype={'group': str})


def label(fig, x, y, msg, color=INK, size=7.5, bold=False, ha='left'):
    return fig.text(x / 180, 1 - y / HEIGHT, msg, va='center', ha=ha, color=color,
                    fontsize=size, fontweight='bold' if bold else 'normal')


def orientation(ax, labels=True):
    """Use the continuous branch passing through +90 degrees at mitotic exit."""
    ticks = np.arange(90, -91, -45)
    ax.set_yticks(ticks, ['90°', '45°', '0°', '−45°', '−90°'])
    ax.set_ylim(-98, 104)
    ax.tick_params(axis='y', pad=10, length=0)
    # Orientation glyphs share a fixed display size, even on non-square axes.
    for angle in ticks:
        x, y = -.045, (angle + 98) / 202
        line = mpl.markers.MarkerStyle('_', transform=mpl.transforms.Affine2D().rotate_deg(angle))
        ax.plot(x, y, marker=line, ls='', color=INK, markersize=6, markeredgewidth=1.1,
                transform=ax.transAxes, clip_on=False)
    if labels:
        ax.set_ylabel('FUCCI axis angle')


def reporter_plane(fig):
    panel(fig, 2, 3.5, 'a', 'FUCCI progression after mitosis')
    ax = axes(fig, 13.5, 10, 46, 46)
    plane = read('fig2a-progression-path')
    x, y = plane.mean_geminin, plane.mean_cdt1
    ax.set_xlim(-.06, .89)
    ax.set_ylim(.26, 1.21)
    ax.set_aspect('equal')
    ax.set_xlabel('Geminin (normalized log)')
    ax.set_ylabel('Cdt1 (normalized log)')
    ax.set_xticks(np.arange(0, .81, .2))
    ax.set_yticks(np.arange(.4, 1.21, .2))
    ax.plot(x, y, lw=1.4, color=INK, zorder=4)
    whole = np.isclose(plane.age_h % 1, 0) & plane.ellipse_major_sd.isna()
    ax.plot(x[whole], y[whole], 'o', color=INK, ms=3.2, mec='white', mew=.3, zorder=5)
    locations = [(.133, .52), (.224, .695), (.28, 1.087), (.57, .565)]
    for (_, row), color, xy in zip(plane.dropna().iterrows(), [PURPLE, BLUE, TEAL, ORANGE], locations):
        center = row.mean_geminin, row.mean_cdt1
        radii = row.ellipse_major_sd, row.ellipse_minor_sd
        ax.add_patch(Ellipse(center, *(2 * np.asarray(radii)), angle=row.major_axis_deg,
                             fc=mpl.colors.to_rgba(color, .14), ec=color, lw=1, zorder=2))
        # Arrowhead centred on the path, 2.2 mm long, turned along the local tangent.
        along = np.array([row.arrow_end_geminin, row.arrow_end_cdt1]) - center
        along *= 1.1 * .95 / 46 / np.hypot(*along)
        across = .85 * np.array([-along[1], along[0]])
        ax.add_patch(Polygon([center + along, center - along + across, center - along - across],
                             fc=color, ec='white', lw=.4, joinstyle='round', zorder=6))
        ax.text(*xy, f'{row.age_h:g} h', color=color, size=7.8, weight='bold',
                ha='center' if row.age_h > 1.5 else 'left', va='center')
    ax.text(.875, .304, '354 untreated cells', color=SLATE, ha='right', size=7.5)


def alignment(fig):
    panel(fig, 64, 3.5, 'b', 'The axis follows the mean path')
    ax = axes(fig, 81, 10, 38, 46)
    curves = read('axis-tangent-curves')
    for key, sub in curves[curves.group != 'drug'].groupby('group'):
        t = sub.age_h
        theta = np.rad2deg(np.unwrap(2 * np.deg2rad(sub.axis_deg))) / 2
        if key == '0303':
            ax.plot(t, theta, color=UNTREATED, lw=1.65, zorder=4, label='Axis, 0303')
            ax.plot(t, theta - sub.axis_minus_tangent_deg, color=INK,
                    ls=(0, (3, 1.4)), lw=1.1, zorder=5, label='Tangent, 0303')
        else:
            ax.plot(t, theta, color=FAINT, lw=.7, alpha=.8, zorder=2,
                    label='Other 8 axes' if key == '0403' else None)
    orientation(ax)
    ax.set_xlim(1, 10)
    ax.set_xticks([1, 4, 7, 10])
    ax.set_xlabel('Hours after division')
    ax.legend(loc='lower left', handlelength=1.6, handletextpad=.5, fontsize=7.2,
              labelspacing=.3, borderaxespad=.1, frameon=False)


def pace(fig):
    panel(fig, 124, 3.5, 'c', 'Longer G1, slower rotation')
    ax = axes(fig, 136, 10, 41, 46)
    strata = read('within-acquisition-strata')
    for _, sub in strata.groupby('group'):
        sub = sub.sort_values('g1_tertile')
        ax.plot(sub.mean_g1, sub.slope_deg_h, 'o-', lw=.7, color=FAINT, ms=2.6,
                mec='white', mew=.35, zorder=2)
    data = read('acquisition-summary')
    data = data[data.group != 'drug']
    model = read('time-rescaling-calibration')
    model = model[model.reference == 'pooled untreated'].sort_values('pace_scale')
    dur = 'geminin_onset_0.3_median'
    gx = model.pace_scale * data[dur].median()
    ok = gx.between(2.9, 10.1)
    ax.plot(gx[ok], model.predicted_slope_deg_h[ok], color=INK, dashes=(1.4, 1.5), lw=1.1)
    for series, color, face in [('early', PURPLE, PURPLE), ('late', TEAL, 'white')]:
        sub = data[data.series == series]
        y = sub.slope_from_frame6
        ax.errorbar(sub[dur], y, yerr=[y - sub.slope_ci_low, sub.slope_ci_high - y],
                    fmt='o', ms=3.9, elinewidth=.8, capsize=1.3, mfc=face, mec=color,
                    mew=.85, color=color, zorder=4)
    ax.set_xlim(2.8, 10.2)
    ax.set_ylim(-28, 10.5)
    ax.set_xticks([3, 5, 7, 9])
    ax.set_yticks([-25, -20, -15, -10, -5, 0, 5])
    ax.set_xlabel('G1 duration (h)')
    ax.set_ylabel('Rotation rate (°/h)')
    h = [Line2D([], [], color=FAINT, marker='o', ms=2.4, lw=.7, label='Tertiles'),
         Line2D([], [], color=INK, lw=1, dashes=(1.4, 1.5), label='Rescaled'),
         Line2D([], [], color=PURPLE, marker='o', ms=3.6, lw=0, label='Series 1'),
         Line2D([], [], color=TEAL, marker='o', ms=3.6, mfc='white', lw=0, label='Series 2')]
    ax.legend(handles=h, ncols=2, loc='upper left', borderaxespad=.2, handlelength=1.2,
              columnspacing=.8, labelspacing=.3, handletextpad=.4, fontsize=7.1, frameon=False)


def snapshots(fig, curves):
    panel(fig, 2, 70, 'd', 'FUCCI profiles and anisotropy under CDK4/6 inhibition')
    label(fig, 178, 70, 'Geminin (x) and Cdt1 (y)',
          color=SLATE, ha='right', size=7.2)
    key = axes(fig, 114, 69.1, 14, 1.8)
    key.imshow(fucci(np.linspace(0, .9, 181))[None, :, :], aspect='auto', interpolation='nearest')
    key.set_axis_off()
    label(fig, 113.1, 70, 'G1', size=7.2, ha='right')
    label(fig, 128.9, 70, 'S–G2–M', size=7.2)
    for i, ((key, color), cohort, group, title) in enumerate(zip(
            GROUPS, ['test', 'drug'], ['0303', 'drug'], ['Untreated', 'Palbociclib'])):
        labels = _read_archive(ARCHIVES[cohort], cohort)
        z = complex_matrix(labels.values(), 124)
        theta, rho = dense_axes(z)
        dense = curves[curves.group == key].sort_values('frame')
        assert np.allclose(dense.gap, rho) and np.allclose(dense.axis_deg, theta)
        y = 77.1 + i * 14.4
        label(fig, 21, y + 4.9, title, color, 7.8, True, ha='right')
        label(fig, 21, y + 8.8, '0303' if not i else '10 nM', color, 7.5, ha='right')
        for hour in range(1, 11):
            x = 23.5 + (hour - 1) * 15.55
            w = 13.35
            if i == 0:
                label(fig, x + w / 2, y - 2.25, f'{hour} h', size=7.5, ha='center')
            ax = axes(fig, x, y, w, w)
            a = z[:, 12 * hour]
            ax.set(xlim=(-.18, 1.31), ylim=(-.33, 1.16))
            ax.set_facecolor(mpl.colors.to_rgba(color, .039))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.scatter(a.real, a.imag, c=fucci(a.real), s=2.1 if not i else 3.2,
                       alpha=.5 if not i else .75, linewidths=0)
            cov = np.cov(a.real, a.imag)
            minor, major = np.sqrt(np.linalg.eigvalsh(cov))
            ell = Ellipse((a.real.mean(), a.imag.mean()), 2 * major, 2 * minor,
                          angle=theta[12 * hour], ec=INK, fc='none', lw=.65, zorder=5)
            ell.set_path_effects([pe.Stroke(linewidth=1.15, foreground='white'), pe.Normal()])
            ax.add_patch(ell)
            # A single numeric label quantifies cloud shape without rescaling it.
            ax.text(.5, .085, f'{rho[12 * hour]:.2f}', ha='center', va='center',
                    fontsize=7.2, color=INK, transform=ax.transAxes,
                    path_effects=[pe.withStroke(linewidth=1.3, foreground='white')])


def time_courses(fig):
    curves = read('drug-dense-curves')
    snapshots(fig, curves)
    label(fig, 2, 110, 'Axis rotation and anisotropy', size=9.2, bold=True)
    d1 = axes(fig, 19, 115.2, 48, 19.8)
    d2 = axes(fig, 19, 137, 48, 12)
    for key, color in GROUPS:
        sub = curves[(curves.group == key) & curves.age_h.between(.5, 10)]
        t = sub.age_h
        keep = sub.gap_ci_low >= .15
        d1.fill_between(t, (sub.axis_ci_low + 180).where(keep), (sub.axis_ci_high + 180).where(keep),
                        lw=0, fc=color, alpha=.22)
        d1.plot(t, (sub.axis_deg + 180).where(keep), color=color, lw=1.25)
        d2.fill_between(t, sub.gap_ci_low, sub.gap_ci_high, lw=0, fc=color, alpha=.22)
        d2.plot(t, sub.gap, color=color, lw=1.15)
    orientation(d1, False)
    d1.set_ylabel('Angle')
    d1.tick_params(axis='x', labelbottom=False)
    d2.set_ylabel('Anisotropy')
    d2.set_xlabel('Hours after division')
    d2.set_ylim(0, 1)
    d2.set_yticks([0, .5, 1], ['0', '0.5', '1'])
    d2.axhline(.15, color=INK, lw=.62, dashes=(2, 1.3))
    for ax in (d1, d2):
        ax.set_xlim(.5, 10)
        ax.set_xticks([1, 4, 7, 10])
    d1.text(4.6, 63, 'Palbociclib', color=DRUG, size=7.4)
    d1.text(.85, -67, 'Untreated', color=UNTREATED, size=7.4)


def duration(fig):
    panel(fig, 71, 110, 'e', 'Time to next division')
    ax = axes(fig, 84.5, 115.2, 37, 33.8)
    tracks = read('track-markers')
    for group, color, count in [('0303', UNTREATED, 358), ('drug', DRUG, 73)]:
        t = np.sort(tracks.loc[tracks.group == group, 'cycle'].to_numpy())
        assert len(t) == count
        median = np.median(t)
        cdf = 100 * np.arange(1, count + 1) / count
        ax.step(np.r_[6, t, 54], np.r_[0, cdf, 100], where='post', lw=1.35, color=color)
        ax.plot([median] * 2, [0, 50], lw=.8, color=color, dashes=(2, 1.6))
        ax.plot(median, 50, 'o', color=color, ms=4.5, mec='white', mew=.6)
        ax.text(median + .6, 39 if group == 'drug' else 22, f'{median:.1f} h', ha='left',
                va='center', color=color, weight='bold', size=7.8,
                path_effects=[pe.withStroke(linewidth=2, foreground='white')])
    ax.set_xlim(6, 54)
    ax.set_ylim(-2, 104)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticks([10, 20, 30, 40, 50])
    ax.set_xlabel('Cycle duration (h)')
    ax.set_ylabel('Cells divided (%)')


def precision(fig):
    panel(fig, 124, 110, 'f', 'Angular information')
    ax = axes(fig, 140, 115.2, 37, 33.8)
    info = read('information-profiles')
    for key, color in GROUPS:
        sub = info[info.group == key]
        t, q = sub.age_h.values, sub.per_cell_information.values
        ax.plot(t, q, color=color, lw=1.25)
        if key == 'drug':
            ax.text(3.75, .012, 'Palbociclib', size=7.6, weight='bold', color=DRUG, ha='center', va='center')
        else:
            ax.text(6.4, 3.6, 'Untreated', size=7.6, weight='bold', color=UNTREATED, ha='right', va='center')
    ax.set_yscale('log')
    ax.set_xlim(.5, 6.5)
    ax.set_ylim(.0004, 100)
    ax.set_xticks([1, 2, 3, 4, 5, 6])
    ax.set_yticks([.001, .01, .1, 1, 10, 100])
    ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_ylabel(r'Information per cell (rad$^{-2}$)')
    ax.set_xlabel('Hours after division')


def main():
    fig = canvas(HEIGHT)
    reporter_plane(fig)
    alignment(fig)
    pace(fig)
    time_courses(fig)
    duration(fig)
    precision(fig)
    save(fig, 2)


if __name__ == '__main__':
    main()
