"""Figure 5. Destructive replay of untreated RPE1 cells. All distances in mm."""
import sys
from style import *
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, Wedge
sys.path.insert(0, str(ROOT / 'rpe1-destructive'))
import common as cm

H = 156
RESULTS = ROOT / 'rpe1-destructive' / 'results'
IDS = list(cm.ACQUISITIONS)
RIVAL = 60  # deg/h


def note(fig, x, y, label, color=INK, size=7.5, align='left', bold=False, **kw):
    fig.text(x / 180, 1 - y / H, label, ha=align, va='center', color=color,
             fontsize=size, weight='bold' if bold else 'normal', **kw)


def offset(hours):
    """Acute axial angle gained by a 60 deg/h rival after the given time."""
    return np.abs((RIVAL * np.asarray(hours, float) + 90) % 180 - 90)


def compass(ax, centre, radius, angle, delta, lw=1.2, dashed=.95, length=1.22, wedge=True):
    """Measured axis (solid), rival axes (dashed) and the angle between them (gold)."""
    x, y = centre
    signs = (1,) if delta > 89.99 else (1, -1)
    if wedge and delta > .01:
        for s in signs:
            for flip in (0, 180):
                a, b = sorted((angle + flip, angle + flip + s * delta))
                ax.add_patch(Wedge(centre, radius, a, b, fc=GOLD, ec='none', alpha=.38, zorder=4))
    for s, ls, c, w, z in [*((s, (0, (2.4, 1.5)), PURPLE, dashed, 7) for s in signs if dashed), (0, '-', INK, lw, 6)]:
        t = np.radians(angle + s * delta)
        dx, dy = length * radius * np.cos(t), length * radius * np.sin(t)
        ax.plot([x - dx, x + dx], [y - dy, y + dy], color=c, lw=w, ls=ls, zorder=z,
                solid_capstyle='round')


def snapshots(fig):
    """First shifted draw of destructive_replay.run_population, with its middle group
    also read at the equal-spacing and late quarter-turn times."""
    tracks, _ = cm.load_labels(cm.TEST, 'test')
    _, ids = cm.split(sorted(tracks), (0.5, 0.5))
    ids = np.asarray(ids)
    pool = cm.complex_matrix(tracks, ids, 79)
    draw = cm.destructive_draws(np.random.default_rng(cm.seed(1, 1, 6, 50, 0)), len(ids), 1, 50)[0]
    assert np.unique(draw).size == 150
    data = Path(__file__).with_name('data')
    points = pd.read_csv(data / 'Figure-05a-FUCCI.csv', dtype={'track': str, 'acquisition': str})
    other = pd.read_csv(data / 'Figure-05a-alternatives.csv', dtype={'track': str})
    assert len(points) == 150 and points.track.nunique() == 150 and len(other) == 100
    panels = [(0, 0, '0 h', 'First'), (1, 31, '2 h 35 min', 'Shifted'), (1, 36, '3 h', 'Equal spacing'),
              (1, 54, '4 h 30 min', 'Quarter turn'), (2, 72, '6 h', 'Last')]
    side, left, moments = 24.2, 11.8, []
    fig.add_artist(mpl.patches.FancyBboxPatch(
        ((left + side + 1.1) / 180, 1 - 47.6 / H), (3 * side + 5.2) / 180, 40.9 / H,
        boxstyle='round,pad=0,rounding_size=.008', fc='#F3F7F8', ec='none', zorder=-3,
        mutation_aspect=180 / H, transform=fig.transFigure))
    note(fig, left + 2.5 * side + 3.7, 9.3, 'Same 50 cells at three candidate middle harvests', SLATE, 7.5, 'center')
    for i, (group, frame, time, name) in enumerate(panels):
        x = left + i * (side + 1.85)
        z = pool[draw[group], 6 + frame]
        if frame in (0, 31, 72):
            check = points[points.visit == group + 1].set_index('track').loc[ids[draw[group]]]
            moments.append(cm.moments(z[None, :])[0])
        else:
            check = other[other.minutes == frame * 5].set_index('track').loc[ids[draw[group]]]
        np.testing.assert_allclose(z, check.Geminin.to_numpy() + 1j * check.Cdt1.to_numpy(), atol=1e-12)
        ax = axes(fig, x, 19.6, side, side)
        ax.set(xlim=(-.29, 1.15), ylim=(0, 1.44), xticks=[0, .5, 1], yticks=[0, .5, 1])
        ax.set_xticklabels(['0', '0.5', '1'])
        ax.set_yticklabels(['0', '0.5', '1'] if i == 0 else [])
        ax.tick_params(length=1.5, pad=1.5, labelsize=7)
        ax.patch.set_facecolor('white')
        if i == 0:
            ax.set_ylabel('Cdt1 (normalized log)', labelpad=1, fontsize=7.5)
        delta = offset(frame / 12)
        angle = np.degrees(np.angle(np.mean((z - z.mean())**2))) / 2
        if i in (0, 4):
            assert delta < 1e-9
        ax.scatter(z.real, z.imag, s=9, c=fucci(z.real), ec='white', lw=.25, alpha=.92, zorder=3)
        centre = (z.real.mean(), z.imag.mean())
        v, _ = np.linalg.eigh(np.cov([z.real, z.imag]))
        ax.add_patch(Ellipse(centre, *np.sqrt(v[::-1]) * 2, angle=angle, ec=INK, lw=.6, fc='none', zorder=5))
        compass(ax, centre, .33, angle, delta, length=1.13)
        best = i == 3
        note(fig, x + side / 2, 13.5, time, TEAL if best else INK, 8.2, 'center', True)
        note(fig, x + side / 2, 17.1, name, TEAL if best else SLATE, 7.3, 'center', best)
        ax.text(.43, 1.345, 'Rivals match' if delta < .01 else f'Rivals {delta:.0f}° away', ha='center', va='center',
                fontsize=7.3, color=TEAL if best else (PURPLE if delta > .01 else SLATE), weight='bold' if best else 'normal')
        ax.text(1.09, .30, f'{angle:.1f}°'.replace('-', '−'), ha='right', va='center', fontsize=7.2, color=INK, zorder=9)
    note(fig, left + 2.5 * side + 3.7, 49.4, 'Geminin (normalized log)', INK, 7.5, 'center')
    estimate = cm.periodogram_rate(np.asarray(moments)[None, :], cm.SCHEDULES['shifted'])[0]
    assert abs(estimate - (-17.6256)) < 5.1e-5  # archived estimate in destructive-replays.csv.gz


def key(fig):
    y = 54.6
    handles = [((12, 18.6), '-', INK, 1.2, 'Measured axis', 20), ((39.6, 46.2), (0, (2.4, 1.5)), PURPLE, .95,
               'Rival rates, ±60°/h', 47.6)]
    for (a, b), ls, c, lw, label, xt in handles:
        fig.add_artist(Line2D([a / 180, b / 180], [1 - y / H] * 2, transform=fig.transFigure, color=c, lw=lw, ls=ls))
        note(fig, xt, y, label, INK, 7.2)
    bar = axes(fig, 101, y - 1.1, 24, 2.2)
    g = np.linspace(0, .9, 181)
    bar.imshow(fucci(g)[None, :, :], extent=(0, .9, 0, 1), aspect='auto', interpolation='nearest')
    bar.axvline(.3, color='white', lw=.8)
    bar.set_axis_off()
    note(fig, 99.7, y, 'Geminin   G1', INK, 7.2, 'right')
    note(fig, 126.4, y, 'S–G2–M', INK, 7.2)


def protocol_check(fig):
    d = pd.read_csv(RESULTS / 'destructive-summary.csv', dtype={'population': str})
    d = d[(~d.population.str.startswith('0303-A/B')) & (d.schedule == 'shifted')]
    ax = axes(fig, 152.8, 19.6, 24.2, 24.2)
    ax.plot([0, 100], [0, 100], c=SLATE, ls=(0, (3, 2)), lw=.7)
    diffs = []
    for event, color, marker, label in (
        ('kept', SLATE, 'o', 'Retain'),
        ('kept_excl_up', BLUE, '^', 'Excl. +60°/h'),
        ('kept_excl_both', ORANGE, 's', 'Excl. both')):
        comp = d.pivot(index=['population', 'origin', 'n'], columns='protocol', values=event+'_rate') * 100
        x, y = comp.replacement, comp.destructive
        diffs.extend(abs(x - y))
        ax.plot(x, y, ls='none', marker=marker, ms=3.3, color=color, mec='white', mew=.38, label=label, zorder=3)
    assert len(diffs) == 78
    ax.set(xlim=(-5, 105), ylim=(-5, 105), xticks=[0, 50, 100], yticks=[0, 50, 100])
    ax.tick_params(length=1.5, pad=1.5, labelsize=7)
    ax.set_xlabel('With reuse (%)', fontsize=7.5, labelpad=1.5)
    ax.set_ylabel('No reuse (%)', fontsize=7.5, labelpad=.5)
    ax.legend(loc='upper left', bbox_to_anchor=(-.02, 1.03), handlelength=.7, handletextpad=.2,
              fontsize=6.9, labelspacing=.25, borderaxespad=0)
    note(fig, 164.9, 9.3, 'Sampling with and', INK, 7.5, 'center')
    note(fig, 164.9, 12.7, 'without cell reuse', INK, 7.5, 'center')
    note(fig, 164.9, 17.1, f'Median |Δ| {np.median(diffs):.2f} pp', INK, 7.3, 'center', True)


def visits(fig):
    p = pd.read_csv(RESULTS / 'prospective-predictions.csv', dtype={'acquisition': str})
    p = p[(p.origin == 6) & (p.n == 50)].set_index(['schedule', 'acquisition'])
    top, step = 71.2, 6.75
    note(fig, 2, 66.3, 'Design', SLATE, 7.4)
    note(fig, 28.6, 66.3, 'Rivals', SLATE, 7.4, 'center')
    note(fig, 46.5, 66.3, 'Harvests (h)', SLATE, 7.4, 'center')
    note(fig, 82.4, 66.3, 'Joint success (%)', SLATE, 7.4, 'center')
    note(fig, 110.5, 66.3, 'Median', SLATE, 7.4, 'center')
    rows = [('equal', 'Equal spacing', SLATE), ('shifted', 'Shifted', ORANGE),
            ('window-early', 'Quarter turn, early', BLUE), ('window-late', 'Quarter turn, late', BLUE),
            ('planned', 'PPS pilot', TEAL)]
    fig.add_artist(mpl.patches.Rectangle((1 / 180, 1 - (top + 4.5 * step) / H), 115.5 / 180, step / H,
                                         fc=MINT, ec='none', zorder=-3, transform=fig.transFigure))
    glyph = axes(fig, 25.1, top - step / 2, 7, 5 * step)
    glyph.set(xlim=(-3.5, 3.5), ylim=(4.5 * step, -.5 * step))
    glyph.axis('off')
    track = axes(fig, 36, top - step / 2, 21, 5 * step)
    track.set(xlim=(-.35, 6.35), ylim=(4.5, -.5))
    track.axis('off')
    strip = axes(fig, 63, top - step / 2, 38.8, 5 * step)
    strip.set(xlim=(-3, 103), ylim=(4.5, -.5), yticks=[], xticks=[0, 25, 50, 75, 100])
    strip.spines['left'].set_visible(False)
    strip.patch.set_alpha(0)
    strip.tick_params(axis='x', length=1.5, labelsize=7)
    for i, (name, rule, color) in enumerate(rows):
        g = p.loc[name].reindex(IDS)
        assert len(g) == 9 and g.trials.eq(5000).all()
        y = top + i * step
        note(fig, 2, y, rule, color, 7.4, bold=i == 4)
        hours = g.middle_frame.to_numpy() / 12
        glyph.add_patch(Circle((0, i * step), 2.75, fc='white', ec='#B9C8CF', lw=.6, zorder=1))
        if i < 4:
            compass(glyph, (0, i * step), 2.25, 0, offset(hours[0]), lw=1.1, dashed=.95, length=1.05)
        else:
            compass(glyph, (0, i * step), 2.25, 0, np.median(offset(hours)), lw=1.1, dashed=0, length=1.05)
            for h in hours:
                compass(glyph, (0, i * step), 2.25, 0, offset(h), lw=1.1, dashed=.5, length=1.05, wedge=False)
        track.plot([0, 6], [i, i], color='#AFBEC6', lw=.95, zorder=1)
        track.plot([0, 6], [i, i], 'o', color=color, ms=3.3, mec='white', mew=.35, zorder=2)
        if i < 4:
            track.plot(hours[0], i, 'o', color=color, ms=5, mec='white', mew=.45, zorder=3)
        else:
            track.plot(hours, i + np.linspace(-.25, .25, 9), 'o', color=color, ms=2.5, mec='white', mew=.3, zorder=3)
        v = 100 * g.obs_kept_excl_both_rate.to_numpy()
        med = np.median(v)
        spread = np.linspace(-.27, .27, 9)
        strip.plot([v.min(), v.max()], [i, i], color=color, lw=3.6, alpha=.16, solid_capstyle='round', zorder=2)
        strip.plot(v, i + spread, 'o', color=color, ms=3.3, mec='white', mew=.35, zorder=3)
        strip.plot([med, med], [i - .37, i + .37], color=INK, lw=1.2, zorder=4)
        note(fig, 110.5, y, f'{med:.2f}%' if 0 < med < 1 else f'{med:.1f}%', color, 8.1, 'center', True)
    for h in (0, 3, 6):
        note(fig, 36 + 21 * (h + .35) / 6.7, top + 4.5 * step + 2.4, str(h), SLATE, 7, 'center')


def jitter(fig):
    raw = pd.read_csv(RESULTS / 'sync-error-summary.csv')
    ax = axes(fig, 130.5, 67.2, 46.5, 34.38)
    ax.set(xlim=(-5, 125), ylim=(0, 104), xticks=[0, 30, 60, 120], yticks=[0, 25, 50, 75, 100])
    ax.set_xlabel('Release window (min)', labelpad=1)
    ax.set_ylabel('Retain + exclude upper (%)', fontsize=7.5)
    for sched, color, name, marker, spot in [('planned', TEAL, 'PPS pilot', 'o', (66, 93)), ('shifted', ORANGE, 'Shifted', 's', (121, 46))]:
        g = raw[(raw.origin == 6) & (raw.schedule == sched)].sort_values('jitter_min')
        assert list(g.jitter_min) == [0, 30, 60, 120] and g.n.eq(100).all()
        w = g.jitter_min
        obs = g.obs_kept_excl_up_rate * 100
        ax.plot(w, g.pred_kept_excl_up_empirical * 100, ls=(0, (3, 2)), color=color, lw=1.0)
        err = [obs - g.obs_kept_excl_up_low * 100, g.obs_kept_excl_up_high * 100 - obs]
        ax.errorbar(w, obs, yerr=err, color=color, lw=1.4, capsize=1.8, elinewidth=.7,
                    capthick=.65, marker=marker, ms=4, mec='white', mew=.45, zorder=4)
        ax.text(*spot, f'{name}  {obs.iloc[-1]:.1f}%', ha='right', va='center', weight='bold',
                fontsize=7.4, color=color)
    ax.legend(handles=[Line2D([], [], color=INK, lw=1.4, label='Replay'),
                       Line2D([], [], color=INK, lw=1.0, ls=(0, (3, 2)), label='Pilot bootstrap')],
              loc='lower left', bbox_to_anchor=(.01, .0), fontsize=7.2, handlelength=1.7, handletextpad=.4, labelspacing=.3)


def calibrated(fig):
    """Observed clouds; aligned-cloud diagnostics are in Supplementary Table 2."""
    raw = pd.read_csv(RESULTS / 'calibrated-summary.csv', dtype={'population': str})
    raw = raw[(raw.origin == 6) & (raw.n == 50) & raw.population.isin(IDS) & (raw.data == 'observed')]
    raw = raw.set_index(['schedule', 'arcs', 'tolerance']).sort_index()
    rows = [('planned', 'bootstrap', 'Bootstrap arcs', TEAL), ('planned', 'wald', 'Wald arcs', TEAL),
            ('shifted', 'bootstrap', 'Bootstrap arcs', ORANGE), ('shifted', 'wald', 'Wald arcs', ORANGE)]
    top, height = 121, 25.5
    ypos = [0, 1, 2.35, 3.35]
    for y, name, c in [(.5, 'PPS\npilot', TEAL), (2.85, 'Shifted', ORANGE)]:
        note(fig, 2, top + (y + .55) / 4.45 * height, name, c, 7.6, bold=True, linespacing=1.05)
    for j, (event, title) in enumerate([('kept_rate', 'Reference retained (%)'),
                                        ('kept_excl_both_rate', 'Joint success (%)')]):
        ax = axes(fig, 33.5 + 38.5 * j, top, 32.5, height)
        ax.set(xlim=(-4, 104), xticks=[0, 50, 100], ylim=(3.9, -.55), yticks=[])
        ax.spines['left'].set_visible(False)
        ax.set_title(title, fontsize=7.6, pad=3)
        if not j:
            ax.axvline(95, ls=(0, (2, 2)), color=SLATE, lw=.7)
        for y, (sched, arcs, label, color) in zip(ypos, rows):
            if j == 0:
                ax.text(-.05, y, label, transform=ax.get_yaxis_transform(), va='center', ha='right', fontsize=7.3)
            med = {}
            for tol, dy in (('none', -.17), ('declared', .17)):
                g = raw.loc[(sched, arcs, tol)]
                assert len(g) == 9 and g.trials.eq(5000).all()
                v = 100 * g[event].to_numpy()
                med[tol] = np.median(v)
                ax.plot([v.min(), v.max()], [y + dy] * 2, color=color, lw=.8, alpha=.55, zorder=2)
                ax.plot(med[tol], y + dy, 'o', ms=4.6, color=color, mec=color, mew=.9,
                        mfc=color if tol == 'declared' else 'white', zorder=4)
            if j == 1 and sched == 'planned':
                ax.text(1.03, y, f"{med['declared']:.1f}%", weight='bold', color=color, fontsize=7.5,
                        ha='left', va='center', transform=ax.get_yaxis_transform())
    fig.legend(handles=[Line2D([], [], ls='none', marker='o', ms=4.6, mec=INK, mfc='white', mew=.9, label='No allowance'),
                        Line2D([], [], ls='none', marker='o', ms=4.6, mec=INK, mfc=INK, mew=.9, label='Pilot curvature allowance')],
               loc='center', bbox_to_anchor=(68.5 / 180, 1 - 153.4 / H), ncol=2, fontsize=7.4,
               handlelength=1, handletextpad=.3, columnspacing=1.6, borderaxespad=0)


def curvature(fig):
    d = pd.read_csv(RESULTS / 'fig5f-curvature.csv', dtype={'acquisition': str})
    ax = axes(fig, 130.5, 116.5, 46.5, 30)
    ax.axhspan(-22.5, 22.5, color=MINT, lw=0)
    ax.axhspan(-6.25, 6.25, color='#FBE6D9', lw=0)
    for bound, c in [(22.5, TEAL), (6.25, ORANGE)]:
        for sign in (1, -1):
            ax.axhline(sign * bound, ls=(0, (2.5, 1.8)), color=c, lw=.75, zorder=2)
    assert d.acquisition.nunique() == 9 and d.centred_residual_deg.abs().max() < 22.5
    for acq, g in d.groupby('acquisition'):
        ax.plot(g.hours_after_window_start, g.centred_residual_deg, color=INK, alpha=.6, lw=.8)
    ax.text(3, 18.0, 'Quarter turn tolerates ±22.5°', ha='center', va='center', color=TEAL, fontsize=7.4, weight='bold')
    ax.text(3, -17.6, 'Shifted tolerates ±6.25°', ha='center', va='center', color=ORANGE, fontsize=7.4, weight='bold')
    ax.set(xlim=(0, 6), ylim=(-24, 24), xticks=[0, 1.5, 3, 4.5, 6], yticks=[-20, -10, 0, 10, 20])
    ax.set_xticklabels(['0', '1.5', '3', '4.5', '6'])
    ax.set_yticklabels(['−20', '−10', '0', '10', '20'])
    ax.set_xlabel('Hours after window start')
    ax.set_ylabel('Axis residual (°)')


def main():
    fig = canvas(H)
    panel(fig, 1.5, 3.7, 'a', 'A quarter turn moves competing rates off the measured FUCCI axis')
    snapshots(fig)
    key(fig)
    protocol_check(fig)
    panel(fig, 1.5, 60.6, 'b', 'Joint success in nine RPE1 acquisitions')
    visits(fig)
    panel(fig, 118.5, 60.6, 'c', 'Variation in release time')
    jitter(fig)
    panel(fig, 1.5, 112, 'd', 'Curvature allowance and calibration')
    calibrated(fig)
    panel(fig, 118.5, 112, 'e', 'Curvature of the FUCCI axis')
    curvature(fig)
    save(fig, 5)


if __name__ == '__main__':
    main()
