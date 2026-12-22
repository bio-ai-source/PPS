"""Figure 5. Destructive replay of untreated RPE1 cells. All distances in mm."""
import sys
from style import *
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Rectangle
sys.path.insert(0, str(ROOT / 'rpe1-destructive'))
import common as cm

H = 154
RESULTS = ROOT / 'rpe1-destructive' / 'results'
IDS = list(cm.ACQUISITIONS)


def note(fig, x, y, label, color=INK, size=7.5, align='left', bold=False, **kw):
    fig.text(x / 180, 1 - y / H, label, ha=align, va='center', color=color,
             fontsize=size, weight='bold' if bold else 'normal', **kw)


def replay_example(fig):
    """Replicate exactly the first shifted draw of destructive_replay.run_population."""
    tracks, _ = cm.load_labels(cm.TEST, 'test')
    _, ids = cm.split(sorted(tracks), (0.5, 0.5))
    pool = cm.complex_matrix(tracks, ids, 79)
    rng = np.random.default_rng(cm.seed(1, 1, 6, 50, 0))
    draw = cm.destructive_draws(rng, len(ids), 1, 50)[0]
    assert np.unique(draw).size == 150
    positions = (12.5, 45.0, 77.5)
    frames = cm.SCHEDULES['shifted']
    points = pd.read_csv(Path(__file__).with_name('data')/'Figure-05a-FUCCI.csv',dtype={'track':str,'acquisition':str})
    assert len(points)==150 and points.track.nunique()==150
    moments = []
    for i, (x, frame, time) in enumerate(zip(positions, frames, ('0 h', '2 h 35 min', '6 h'))):
        ax = axes(fig, x, 13, 27, 27)
        z = pool[draw[i], 6 + frame]
        check=points[points.visit==i+1].set_index('track').loc[np.asarray(ids)[draw[i]]]
        np.testing.assert_allclose(z,check.Geminin.to_numpy()+1j*check.Cdt1.to_numpy(),atol=1e-12)
        moments.append(cm.moments(z[None, :])[0])
        centre = np.array([z.real.mean(), z.imag.mean()])
        v, u = np.linalg.eigh(np.cov([z.real, z.imag]))
        angle = np.angle(np.mean((z - z.mean())**2), deg=True) / 2
        ax.set(xlim=(-.075, 1.075), ylim=(-.075, 1.075), xticks=[0, .5, 1], yticks=[0, .5, 1])
        ax.set_xticklabels(['0', '0.5', '1'])
        ax.grid(lw=.4, color=GRID)
        ax.tick_params(length=1.5, pad=1.5, labelsize=7)
        if i == 0:
            ax.set_yticklabels(['0', '0.5', '1'])
            ax.set_ylabel('Cdt1')
        else:
            ax.set_yticklabels([])
        ax.scatter(z.real, z.imag, s=10, c=TEAL, ec='white', lw=.28, alpha=.76)
        ellipse = Ellipse(centre, *np.sqrt(v[::-1]) * 2, angle=angle, ec=INK, lw=.75,
                          fc='none', zorder=3)
        ax.add_patch(ellipse)
        ends = centre + np.outer([-1.35, 1.35], u[:, -1]) * np.sqrt(v[-1])
        ax.plot(*ends.T, color=INK, lw=1.2, solid_capstyle='round', zorder=5)
        ax.text(.95, (.86, .27, .24)[i], f'{angle:.1f}°'.replace('-', '−'),
                transform=ax.transAxes, ha='right', va='center', fontsize=8,
                weight='bold', color=INK, bbox=dict(fc='white', ec='none', pad=.3))
        note(fig, x + 13.5, 9.6, time, TEAL, 8, 'center', True)
    estimate = cm.periodogram_rate(np.asarray(moments)[None, :], frames)[0]
    assert abs(estimate - (-17.6256)) < 5.1e-5  # archived estimate in destructive-replays.csv.gz
    note(fig, 58.5, 47.4, 'Geminin', INK, 8, 'center')


def protocol_check(fig):
    d = pd.read_csv(RESULTS / 'destructive-summary.csv', dtype={'population': str})
    d = d[(~d.population.str.startswith('0303-A/B')) & (d.schedule == 'shifted')]
    ax = axes(fig, 121, 9.5, 30.5, 30.5)
    ax.plot([0, 100], [0, 100], c=SLATE, ls=(0, (3, 2)), lw=.8)
    diffs = []
    for event, color, marker, label in (
        ('kept', SLATE, 'o', 'Reference'),
        ('kept_excl_up', BLUE, '^', 'Excl. +60°/h'),
        ('kept_excl_both', ORANGE, 's', 'Excl. both')):
        comp = d.pivot(index=['population', 'origin', 'n'], columns='protocol', values=event+'_rate') * 100
        x, y = comp.replacement, comp.destructive
        diffs.extend(abs(x - y))
        ax.plot(x, y, ls='none', marker=marker, ms=3.7, color=color, mec='white', mew=.42,
                label=label, zorder=3)
    assert len(diffs) == 78
    ax.set(xlim=(-4, 104), ylim=(-4, 104), xticks=[0, 50, 100], yticks=[0, 50, 100])
    ax.set_xlabel('With replacement (%)')
    ax.set_ylabel('No reuse (%)')
    ax.grid()
    ax.legend(loc='center left', bbox_to_anchor=(1.025, .68), handlelength=1,
              handletextpad=.25, fontsize=7, labelspacing=.45, borderaxespad=0)
    note(fig, 154, 30.9, 'Median |Δ|', SLATE, 7.2)
    note(fig, 154, 35.1, f'{np.median(diffs):.2f} pp', INK, 8.6, bold=True)


def visits(fig):
    p = pd.read_csv(RESULTS / 'prospective-predictions.csv', dtype={'acquisition': str})
    p = p[(p.origin == 6) & (p.n == 50)].set_index(['schedule', 'acquisition'])
    m = axes(fig, 0, 58.5, 118, 41)
    m.set(xlim=(0, 118), ylim=(41, 0))
    m.axis('off')
    ramp = mpl.colors.LinearSegmentedColormap.from_list('success', ['#f1f5f6', '#a8d8cb', '#339b8c', '#005950'])
    def label(x, y, val, col=INK, size=7.3, ha='center', weight='normal'):
        m.text(x, y, val, color=col, ha=ha, va='center', fontsize=size, weight=weight)
    label(2, 2.6, 'Design', SLATE, ha='left')
    label(31, 2.6, 'Visits (h)', SLATE)
    label(110.5, 2.6, 'Median', SLATE)
    xs = 46.4 + 6.67 * np.arange(9)
    for x, acq in zip(xs, IDS):
        label(x, 2.6, acq, SLATE, 7)
    rows = [('equal', 'Equal', SLATE), ('shifted', 'Shifted', ORANGE),
            ('window-early', 'Early', BLUE), ('window-late', 'Late', BLUE), ('planned', 'PPS pilot', TEAL)]
    for i, (name, rule, color) in enumerate(rows):
        y = 8.1 + 6.65 * i
        g = p.loc[name].reindex(IDS)
        assert len(g) == 9 and g.trials.eq(5000).all()
        vals = g.obs_kept_excl_both_rate.to_numpy() * 100
        label(2, y, rule, color, 7.6, 'left', 'bold' if i == 4 else 'normal')
        m.plot([21, 41], [y, y], color='#afbec6', lw=1.05, zorder=1)
        m.plot([21, 41], [y, y], 'o', color=color, ms=3.6, mec='white', mew=.4)
        if i < 4:
            m.plot(21 + g.middle_frame.iloc[0] * 20 / 72, y, 'o', color=color, ms=5, mec='white', mew=.45)
        else:
            m.plot(21 + g.middle_frame * 20 / 72, y + np.linspace(-1.4, 1.4, len(g)), 'o',
                   color=color, ms=2.5, mec='white', mew=.35)
        for x, v in zip(xs, vals):
            m.add_patch(Rectangle((x - 3.18, y - 3.09), 6.36, 6.18, color=ramp(v / 100), lw=0))
            label(x, y, f'{v:.1f}' if v >= .1 or v == 0 else '<0.1',
                  'white' if v > 63 else INK, 7)
        med = np.median(vals)
        fmt = f'{med:.2f}' if 0 < med < 1 else f'{med:.1f}'
        label(110.5, y, fmt, color, 8.2, weight='bold')
    for x, h in zip((21, 31, 41), (0, 3, 6)):
        label(x, 40.5, h, SLATE, 7)
    label(73.1, 40.5, 'Joint success by acquisition (%)', INK, 7.5)


def jitter(fig):
    raw = pd.read_csv(RESULTS / 'sync-error-summary.csv')
    ax = axes(fig, 131.5, 63.1, 45.5, 27.8)
    ax.set(xlim=(-5, 125), ylim=(0, 108), xticks=[0, 30, 60, 120], yticks=[0, 25, 50, 75, 100])
    ax.grid(axis='y')
    ax.set_xlabel('Release window (min)')
    ax.set_ylabel('Retain + exclude upper (%)', fontsize=7.2)
    labels = []
    for sched, color, name, marker in [('planned', TEAL, 'PPS pilot', 'o'), ('shifted', ORANGE, 'Shifted', 's')]:
        g = raw[(raw.origin == 6) & (raw.schedule == sched)].sort_values('jitter_min')
        w = g.jitter_min
        obs = g.obs_kept_excl_up_rate * 100
        ax.plot(w, g.pred_kept_excl_up_empirical * 100, ls=(0, (3, 2)), color=color, lw=1.0)
        ax.plot(w, g.pred_kept_excl_up * 100, ls=(0, (.85, 1.55)), color=color, lw=1.12)
        err = [obs - g.obs_kept_excl_up_low * 100, g.obs_kept_excl_up_high * 100 - obs]
        ax.errorbar(w, obs, yerr=err, color=color, lw=1.1, capsize=1.8, elinewidth=.7,
                    capthick=.65, marker=marker, ms=3.2, mec='white', mew=.4, zorder=4)
        labels.append(Line2D([], [], color=color, marker=marker, ls='none', ms=4, label=name))
        ax.text(121, obs.iloc[-1]-8, f'{obs.iloc[-1]:.1f}%', ha='right', va='top', weight='bold',
                fontsize=7, color=color)
    ax.legend(handles=labels, loc='lower left', bbox_to_anchor=(0, -.025), ncol=2,
              handlelength=.7, handletextpad=.26, borderaxespad=.05, columnspacing=.7, fontsize=7)
    handles = [Line2D([], [], color=INK, lw=1.05, ls=ls, label=lbl) for ls, lbl in (
        ('-', 'Replay'), ((0, (3, 2)), 'Bootstrap'), ((0, (.85, 1.55)), 'Gaussian'))]
    ax.add_artist(ax.get_legend())
    ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(.38, 1.01), ncol=3, fontsize=7,
              handlelength=1.38, handletextpad=.26, borderaxespad=.03, columnspacing=.74)


def calibrated(fig):
    raw = pd.read_csv(RESULTS / 'calibrated-summary.csv', dtype={'population': str})
    raw = raw[(raw.origin == 6) & (raw.n == 50) & raw.population.isin(IDS)]
    raw = raw.set_index(['schedule', 'data', 'arcs', 'tolerance']).sort_index()
    variants = [('wald', 'none', 'Wald'), ('wald', 'declared', 'Wald + tol.'),
                ('bootstrap', 'none', 'Bootstrap'), ('bootstrap', 'declared', 'Bootstrap + tol.')]
    for j, (event, title) in enumerate([('kept_rate', 'Reference retained (%)'),
                                        ('kept_excl_both_rate', 'Joint success (%)')]):
        ax = axes(fig, 26.5 + 39.5 * j, 114.5, 33, 28.5)
        ax.set(xlim=(-4, 104), xticks=[0, 50, 100], ylim=(3.51, -.51), yticks=[])
        ax.grid(axis='x')
        ax.spines['left'].set_visible(False)
        for i in (1, 3):
            ax.axhspan(i-.49, i+.49, color='#f0f5f6', lw=0, zorder=-2)
        if not j:
            ax.axvline(95, ls=(0, (2, 2)), color=SLATE, lw=.7)
        ax.set_title(title, fontsize=7.6, pad=3)
        for i, (method, tol, label) in enumerate(variants):
            if j == 0:
                ax.text(-.045, i, label, transform=ax.get_yaxis_transform(), va='center', ha='right',
                        fontsize=7.25, color=INK)
            for k, (sched, color, marker) in enumerate([('shifted', ORANGE, 's'), ('planned', TEAL, 'o')]):
                for l, typ in enumerate(('observed', 'aligned')):
                    g = raw.loc[(sched, typ, method, tol)]
                    assert len(g) == 9
                    vals = g[event].to_numpy() * 100
                    y = i + (.43 * k + .2 * l - .315)
                    ax.plot([min(vals), max(vals)], [y]*2, color=color, lw=.78)
                    ax.plot(np.median(vals), y, marker, ms=3.25, color=color, mec=color, mew=.65,
                            mfc=color if l == 0 else 'white', zorder=4)
                    if j == 1 and k == 1 and l == 0 and tol == 'declared':
                        ax.text(1.045, y, f'{np.median(vals):.1f}%', weight='bold', color=color, fontsize=7.3,
                                ha='left', va='center', transform=ax.get_yaxis_transform())
    handles = [Line2D([], [], marker=m, ls='none', ms=4, mec=c, color=c, mfc=face, label=name) for
               m, c, face, name in [('s', ORANGE, ORANGE, 'Shifted'), ('o', TEAL, TEAL, 'PPS pilot'),
                                     ('o', INK, INK, 'Observed'), ('o', INK, 'white', 'Aligned')]]
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(52/180, 1-151.1/H), ncol=4, fontsize=7.4,
               handlelength=1, handletextpad=.32, columnspacing=1.22, borderaxespad=0)


def curvature(fig):
    d = pd.read_csv(RESULTS / 'fig5f-curvature.csv', dtype={'acquisition': str})
    ax = axes(fig, 124.5, 110, 52, 33.5)
    for bound, c, fill in [(22.5, TEAL, MINT), (6.25, ORANGE, '#ffecdc')]:
        ax.axhspan(-bound, bound, color=fill, lw=0)
        for sign in (1, -1):
            ax.axhline(sign*bound, ls=(0, (2.5, 1.8)), color=c, lw=.75, zorder=2)
    for acq, g in d.groupby('acquisition'):
        ax.plot(g.hours_after_window_start, g.centred_residual_deg, color=INK, alpha=.68, lw=.78)
    ax.text(3, 18.4, 'Quarter turn   ±22.5°', ha='center', va='center', color=TEAL, fontsize=7.4, weight='bold')
    ax.annotate('Shifted   ±6.25°', xy=(2.64, -6.25), xytext=(2.64, -17.2),
                ha='center', va='center', color=ORANGE, fontsize=7.4, weight='bold',
                arrowprops=dict(arrowstyle='-|>', lw=.8, color=ORANGE, mutation_scale=6))
    ax.set(xlim=(0, 6), ylim=(-24, 24), xticks=[0, 1.5, 3, 4.5, 6], yticks=[-20, -10, 0, 10, 20])
    ax.set_xticklabels(['0', '1.5', '3', '4.5', '6'])
    ax.set_xlabel('Hours after window start')
    ax.set_ylabel('Axis residual (°)')


def main():
    fig = canvas(H)
    panel(fig, 1.5, 3.7, 'a', 'Untreated RPE1 cells sampled once per track')
    note(fig, 113, 3.7, 'Agreement across 78 comparisons', INK, 8.6, bold=True)
    replay_example(fig)
    protocol_check(fig)
    panel(fig, 1.5, 54.5, 'b', 'Moving the middle collection in nine RPE1 acquisitions')
    visits(fig)
    panel(fig, 118, 54.5, 'c', 'Variation in release time')
    jitter(fig)
    panel(fig, 1.5, 105, 'd', 'Pilot tolerance and interval calibration')
    calibrated(fig)
    panel(fig, 111.5, 105, 'e', 'Curvature of the FUCCI axis')
    curvature(fig)
    save(fig, 5)


if __name__ == '__main__':
    main()
