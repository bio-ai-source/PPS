"""Figure 7. Sampling palbociclib-treated RPE1 cells at informative ages."""
import sys
from style import *
from matplotlib.patches import Ellipse, Rectangle
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

sys.path.insert(0, str(ROOT / 'rpe1-biology'))
from common import ARCHIVES, _read_archive, complex_matrix, per_cell_information

H = 166
BIO = ROOT / 'rpe1-biology' / 'results'
ROB = ROOT / 'drug-robustness' / 'results'
ARC = 'angle (studentized bootstrap)'
PPS = 'PPS, treated weights'
DESIGNS = [
    (PPS, 'PPS, treated weights', TEAL),
    ('Unweighted window', 'Unweighted window', PURPLE),
    ('PPS, untreated weights', 'PPS, untreated weights', BLUE),
    ('Unweighted window, tied twin', 'Unweighted, tied', PURPLE),
    ('Quarter turn, early', 'Early quarter turn', ORANGE),
    ('Quarter turn, late', 'Late quarter turn', ORANGE),
    ('Shifted', 'Shifted', SLATE),
    ('Unweighted window, mirrored', 'Unweighted, mirrored', PURPLE),
    ('Equal', 'Equal spacing', SLATE)
]
GLOW = mpl.colors.LinearSegmentedColormap.from_list('glow', ['#FFFFFF', '#FBF1DD', '#F2D49A', '#E3AC4C'])
FRAME = (-.27, .27, -.27, .83)  # Geminin and Cdt1 limits of the centred frames, which hold all 73 cells


def label(fig, x, y, s, size=7.5, color=INK, bold=False, ha='left', **kw):
    fig.text(x/180, 1-y/H, s, ha=ha, va='center', color=color,
             fontsize=size, weight='bold' if bold else 'normal', **kw)


def biology(fig):
    panel(fig, 2, 3.5, 'a', 'The FUCCI axis is most informative 30–90 min after division under palbociclib')
    info = pd.read_csv(BIO / 'information-profiles.csv')
    ax = axes(fig, 15, 11.3, 55, 33.62)
    ax.axvspan(30, 90, fc=MINT, lw=0)
    for name, color in [('0303 control', BLUE), ('drug', ORANGE)]:
        table = info[info.group == name]
        ax.plot(table.frame * 5, table.per_cell_information, color=color, lw=1.45)
    ax.set_yscale('log')
    ax.set_ylim(4e-4, 150)
    ax.set_yticks([.001, .01, .1, 1, 10, 100], ['0.001', '0.01', '0.1', '1', '10', '100'])
    ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xlim(30, 390)
    ax.set_xticks([30, 90, 210, 300, 390])
    ax.set_xlabel('Minutes after division')
    ax.set_ylabel('Information per cell')
    ax.text(385, 3.0, 'Untreated', color=BLUE, ha='right', size=7.6, weight='bold')
    ax.text(292, .0065, 'Palbociclib', color=ORANGE, ha='right', size=7.6, weight='bold')
    drug = table.set_index('frame')
    ax.plot([30, 80, 90], drug.loc[[6, 16, 18], 'per_cell_information'],
            'o', ms=4.6, mfc=TEAL, mew=.55, mec='white', zorder=8, clip_on=False)
    ax.plot([210, 390], drug.loc[[42, 78], 'per_cell_information'],
            's', ms=4.2, mfc=SLATE, mew=.55, mec='white', zorder=8, clip_on=False)

    # Every treated cell, centred on the population mean at each harvest.
    z = complex_matrix(_read_archive(ARCHIVES['drug'], 'drug').values(), 79)
    assert len(z) == 73
    assert np.allclose(per_cell_information(z)[6:], table.per_cell_information)
    left, scale, gap = 80.0, 25.2, 5.6
    wide, tall = scale * (FRAME[1] - FRAME[0]), scale * (FRAME[3] - FRAME[2])
    top = 17.2
    for x0, n, text, c in [(left, 3, 'PPS harvests', TEAL), (left + 3 * (wide + gap), 2, 'Later, equal spacing', SLATE)]:
        w = n * wide + (n - 1) * gap
        label(fig, x0 + w / 2, 9.7, text, 7.8, c, True, 'center')
        fig.add_artist(Line2D([x0 / 180, (x0 + w) / 180], [1 - 11.9 / H] * 2, color=c, lw=1.1, transform=fig.transFigure))
    for i, minute in enumerate([30, 80, 90, 210, 390]):
        x = left + i * (wide + gap)
        v = z[:, minute//5]
        values, vectors = np.linalg.eigh(np.cov(v.real, v.imag))
        ang = np.degrees(np.arctan2(*vectors[::-1, 1]))
        rho = np.diff(values)[0] / values.sum()
        assert np.isclose(rho, drug.loc[minute//5, 'gap'])
        early = i < 3
        a = axes(fig, x, top, wide, tall)
        a.set(xlim=FRAME[:2], ylim=FRAME[2:], xticks=[], yticks=[])
        a.spines[:].set_visible(True)
        a.spines[:].set_color('#C9D5DB')
        d = v - v.mean()
        assert (abs(d.real) < FRAME[1]).all() and (d.imag > FRAME[2]).all() and (d.imag < FRAME[3]).all()
        a.scatter(d.real, d.imag, s=8, c=fucci(v.real), ec='white', lw=.25, alpha=.9, zorder=3, clip_on=False)
        a.add_patch(Ellipse((0, 0), *(4*np.sqrt(values[::-1])), angle=ang, ec=INK, fc='none', lw=.95, zorder=5))
        if rho > .3:
            u = vectors[:, 1] * 2 * np.sqrt(values[1])
            a.plot([-u[0], u[0]], [-u[1], u[1]], color=INK, lw=1.0, zorder=6, solid_capstyle='butt')
        label(fig, x + wide/2, 14.7, f'{minute} min', 7.6, INK, False, 'center')
        label(fig, x + wide/2, top + tall + 2.5, f'ρ = {rho:.2f}', 7.8, TEAL if early else SLATE, True, 'center')
    y = top + tall + 6.4
    label(fig, left, y, 'Centred Geminin (x) and Cdt1 (y)', 7.2, SLATE)
    bar = axes(fig, 138.5, y - 1.0, 20, 2.0)
    bar.imshow(fucci(np.linspace(0, .9, 181))[None, :, :], extent=(0, .9, 0, 1), aspect='auto', interpolation='nearest')
    bar.axvline(.3, color='white', lw=.8)
    bar.set_axis_off()
    label(fig, 137.4, y, 'G1', 7.2, INK, ha='right')
    label(fig, 159.8, y, 'S–G2–M', 7.2, INK)
    return drug


def timing(fig, plr, drug):
    panel(fig, 2, 57.5, 'b', 'Visit timing and joint success at 24 treated cells per visit')
    pc = pd.read_csv(ROB / 'power-curves.csv')
    tw = pd.read_csv(ROB / 'window-twins.csv')
    nrow, row_h, y0 = len(DESIGNS), 4.55, 71.2
    label(fig, 2, 64.2, 'Sampling rule', 7.5, SLATE)
    label(fig, 55, 64.2, 'Harvests (min after division)', 7.5, SLATE, ha='center')
    label(fig, 98.5, 64.2, 'Joint success (%)', 7.5, SLATE, ha='center')
    fig.add_artist(Rectangle((1/180, 1-(y0+row_h)/H), 117.5/180, row_h/H, fc=MINT, ec='none', zorder=-3,
                             transform=fig.transFigure))
    visits = axes(fig, 35.5, y0, 39, row_h*nrow)
    visits.set(xlim=(20, 400), ylim=(nrow-.5, -.5))
    # Background: treated-cell information on a log scale, the profile in panel a.
    grid = np.log10(drug.per_cell_information.to_numpy())
    edges = np.r_[27.5, drug.index.to_numpy()*5 + 2.5]
    visits.pcolormesh(edges, [-.5, nrow-.5], grid[None, :], cmap=GLOW, vmin=-2, vmax=grid.max(), lw=0,
                      rasterized=True, zorder=0)
    visits.set_xticks([30, 90, 210, 300, 390])
    visits.xaxis.tick_top()
    visits.tick_params(axis='x', length=0, labelsize=7, pad=1)
    visits.set_yticks([])
    visits.spines[:].set_visible(False)
    bars = axes(fig, 78.5, y0, 28.5, row_h*nrow)
    bars.set(xlim=(0, 100), ylim=(nrow-.5, -.5), yticks=[], xticks=[0, 50, 100])
    bars.patch.set_alpha(0)
    bars.spines['left'].set_visible(False)
    bars.tick_params(axis='x', length=1.6, labelsize=7)
    for i, (name, text, color) in enumerate(DESIGNS):
        pos = y0 + (i+.5)*row_h
        s = plr[plr.design == name].set_index('n')
        assert s.replays.eq(2000).all() if 'replays' in s else True
        tab = tw if name.startswith('Unweighted') else pc
        arc = tab[(tab.design == name) & (tab.n == 24) & (tab.arc_method == ARC)].iloc[0]
        assert arc.frames == s.loc[24, 'frames']
        mins = np.array(list(map(int, arc.frames.split()))) * 5 + 30
        if i == 0:
            assert list(mins) == [30, 80, 90]
        label(fig, 2, pos, text, 7.4, color, i == 0)
        visits.plot([mins.min(), mins.max()], [i, i], color=color, lw=1.0, zorder=3)
        visits.plot(mins, [i]*3, 'o', color=color, ms=4.7 if i == 0 else 4.1, mec='white', mew=.5, zorder=4)
        p = 100 * s.loc[24, 'both_excluded']
        bars.barh(i, p, height=.56, color=color, alpha=1 if i == 0 else .5, lw=0, zorder=2)
        bars.plot(100 * arc.both_excluded, i, 'D', ms=3.2, mfc='white', mec=INK, mew=.75, zorder=5, clip_on=False)
        label(fig, 118, pos, f'{p:.2f}', 7.4, color, i == 0, 'right')
    y = y0 + nrow*row_h + 3.4
    ramp = axes(fig, 47, y - .95, 14, 1.9)
    ramp.imshow(np.linspace(0, 1, 100)[None, :], cmap=GLOW, aspect='auto')
    ramp.set_xticks([]); ramp.set_yticks([])
    ramp.spines[:].set_visible(True)
    ramp.spines[:].set_linewidth(.4)
    label(fig, 45.8, y, 'Information   low', 7.1, SLATE, ha='right')
    label(fig, 62.2, y, 'high', 7.1, SLATE)
    fig.legend(handles=[Rectangle((0, 0), 1, 1, fc=SLATE, alpha=.6, lw=0, label='Profile set'),
                        Line2D([], [], ls='none', marker='D', ms=3.4, mfc='white', mec=INK, mew=.75, label='Bootstrap arcs')],
               loc='center', bbox_to_anchor=(98.5/180, 1-68.3/H), ncol=2, fontsize=7.1, handlelength=1,
               handleheight=.75, handletextpad=.4, columnspacing=1.1, borderaxespad=0)


def budget(fig, plr):
    panel(fig, 118.5, 57.5, 'c', 'Joint success by budget')
    ax = axes(fig, 134.5, 64.5, 25.5, 47.65)
    cells = sorted(plr.n.unique())
    assert cells == [6, 8, 12, 16, 20, 24]
    ax.axhline(80, color=SLATE, lw=.7, ls=(0, (3, 2)))
    ends = {PPS: 98, 'Unweighted window': 84.8, 'PPS, untreated weights': 76.0,
            'Unweighted window, tied twin': 59.8, 'Quarter turn, early': 49, 'Quarter turn, late': 20.5,
            'Shifted': 8.2, 'Equal': 0}
    short = {PPS: 'PPS, treated', 'Unweighted window': 'Unweighted', 'PPS, untreated weights': 'PPS, untreated',
             'Unweighted window, tied twin': 'Tied', 'Quarter turn, early': 'Early quarter',
             'Quarter turn, late': 'Late quarter', 'Shifted': 'Shifted', 'Equal': 'Mirrored, equal'}
    for name, _, color in DESIGNS[::-1]:
        s = plr[plr.design == name].sort_values('n')
        lead = name == PPS
        named = name in (PPS, 'Unweighted window', 'PPS, untreated weights', 'Quarter turn, early')
        ax.plot(s.n, 100*s.both_excluded, color=color, alpha=1 if named else .5, lw=2 if lead else (1.25 if named else .95),
                marker='o', ms=4.5 if lead else (3.4 if named else 2.6), mec='white', mew=.4,
                zorder=6 if lead else (4 if named else 2), clip_on=False)
        if name in ends:
            ax.text(25.6, ends[name], short[name], color=color, fontsize=7.2, ha='left', va='center',
                    weight='bold' if lead else 'normal')
    ax.set(xlim=(5, 24.6), ylim=(-2, 102), yticks=[0, 20, 40, 60, 80, 100])
    ax.set_xticks(cells)
    ax.set_xlabel('Treated cells per visit')
    ax.set_ylabel('Joint success (%)')


def cohorts(fig):
    panel(fig, 2, 123, 'd', 'Gain from treatment-specific PPS after replanning')
    data = pd.read_csv(ROB / 'cohort-bootstrap-plr.csv')
    ax = axes(fig, 33, 131.5, 50, 24.8)
    ax.set(xlim=(-28, 90), ylim=(3.0, -.02), yticks=[])
    ax.set_xticks([-20, 0, 20, 40, 60, 80])
    ax.axvspan(-28, 0, color='#F0F3F5', lw=0, zorder=0)
    ax.axvline(0, lw=.9, color=INK)
    ax.set_xlabel('Paired gain in joint success (percentage points)')
    ax.spines['left'].set_visible(False)
    label(fig, 2, 128.6, '200 resampled cohorts', 7.4, SLATE)
    label(fig, 90, 128.6, 'Median', 7.4, SLATE, ha='center')
    label(fig, 104.5, 128.6, 'PPS ahead', 7.4, SLATE, ha='center')
    x = np.linspace(-28, 90, 700)
    for i, (key, title, color) in enumerate([('unweighted_window', 'vs unweighted\nwindow', PURPLE),
                                             ('pps_untreated_weights', 'vs PPS, untreated\nweights', BLUE),
                                             ('quarter_turn_early', 'vs early quarter\nturn', ORANGE)]):
        base = i + .93
        label(fig, 2, 131.5 + (i+.55)*24.8/3.02, title, 7.3, color, linespacing=1.05)
        for j, n in enumerate((16, 24)):
            q = data[data.n == n]
            d = 100*(q.pps_treated_weights_both - q[key+'_both']).to_numpy()
            assert len(d) == 200
            k = gaussian_kde(d)(x)
            y = base - k/.055*.86
            if j:
                ax.fill_between(x, base, y, color=color, alpha=.32, lw=0, zorder=3)
            ax.plot(x, y, color=color, lw=1.1 if j else .9, ls='-' if j else (0, (3, 1.6)), zorder=4)
            med = np.median(d)
            if j:
                ax.plot(med, base, '^', color=color, ms=4, mec='white', mew=.4, zorder=6, clip_on=False)
            pos = 131.5 + (i + (.36 if not j else .74))*24.8/3.02
            label(fig, 90, pos, f'+{med:.2f}', 7.3, color, bool(j), 'center')
            label(fig, 104.5, pos, f'{100*(d > 0).mean():.1f}%', 7.3, color, bool(j), 'center')
    fig.legend(handles=[Line2D([], [], color=INK, lw=.9, ls=(0, (3, 1.6)), label='16 cells'),
                        Rectangle((0, 0), 1, 1, fc=mpl.colors.to_rgba(INK, .3), ec=INK, lw=.8, label='24 cells')],
               ncol=2, loc='center', bbox_to_anchor=(58/180, 1-128.6/H), fontsize=7.3, columnspacing=1.2,
               handletextpad=.4, handlelength=1.5, handleheight=.65, borderaxespad=0)


def retention(fig, plr):
    panel(fig, 118.5, 123, 'e', 'Reference retention at PPS visits')
    ax = axes(fig, 134.5, 129, 42.5, 27.3)
    arcs = pd.read_csv(ROB/'arc-validity.csv')
    a = arcs[arcs.cohort.str.startswith('treated') & (arcs.design == PPS)]
    series = [
        (None, 'Profile set', TEAL, 'o', '-'),
        (ARC, 'Bootstrap arcs', BLUE, '^', (0, (3, 1.5))),
        ('moment ellipse (Wald)', 'Wald ellipse', SLATE, 's', (0, (1.5, 1.2))),
        ('direction only (spatial sign)', 'Spatial sign', PURPLE, 'D', '-'),
        ('angle (delta method)', 'Delta method', ORANGE, 'v', '-')]
    ax.axhspan(95, 102, color=MINT, lw=0, zorder=0)
    ax.axhline(95, lw=.7, color=SLATE, ls='--')
    for method, label_, color, marker, ls in series:
        s = (plr[plr.design == PPS] if method is None else a[a.arc_method == method]).sort_values('n')
        ax.plot(s.n, s.kept*100, lw=1.7 if method is None else 1.0, color=color, ms=4.4 if method is None else 3.6,
                marker=marker, mec='white', mew=.42, ls=ls, label=label_, zorder=6 if method is None else 4)
    ax.set(xlim=(5, 25), ylim=(72, 102))
    ax.set_xticks([6, 8, 12, 16, 20, 24])
    ax.set_yticks([80, 90, 100])
    ax.set_xlabel('Treated cells per visit')
    ax.set_ylabel('Retained (%)')
    ax.legend(loc='lower right', bbox_to_anchor=(1.01, -.01), fontsize=6.9, handlelength=1.5, labelspacing=.16,
              borderaxespad=.1, handletextpad=.35)


def main():
    fig = canvas(H)
    plr = pd.read_csv(ROB/'plr-bootstrap.csv')
    drug = biology(fig)
    timing(fig, plr, drug)
    budget(fig, plr)
    cohorts(fig)
    retention(fig, plr)
    save(fig, 7)


if __name__ == '__main__':
    main()
