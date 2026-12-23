"""Figure 6. RPE1 pilot budgets, mouse clock readouts and sampling schedules."""
from style import *
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse

H = 174
LIGHT = ROOT / 'pilot-light' / 'results'
SCN = ROOT / 'seq-circadian'
UNRESOLVED = [22, 30, 58]  # collections whose 95% region for 200 neurons covers the origin
TRIPLES = [('14-18-54', 'PPS', TEAL, 'o'), ('14-34-54', 'Equal, 20 h', SLATE, 's'),
           ('14-22-58', 'Unweighted', ORANGE, 'v'), ('14-50-58', 'Mirror', PURPLE, '^')]


def note(fig, x, y, label, color=INK, size=7.5, align='left', bold=False, **kw):
    fig.text(x / 180, 1 - y / H, label, ha=align, va='center', color=color,
             fontsize=size, weight='bold' if bold else 'normal', **kw)


def ladder(fig):
    raw = pd.read_csv(LIGHT / 'ladder-rules.csv', dtype={'acquisition': str})
    fixed = raw[(raw.origin == 6) & (raw.n == 50) & (raw.tolerance == 'historical')]
    refit = pd.read_csv(LIGHT / 'ladder-tolerance-aware.csv', dtype={'acquisition': str})
    hist = refit[(refit.origin == 6) & (refit.n == 50) & (refit.rule == 'history, tolerance-aware')]
    rules = [('equal', 'Equal', SLATE), ('shifted', 'Shifted', ORANGE), ('prior only', 'Analytic PPS', TEAL),
             ('history', 'Historical PPS', TEAL), ('snapshot pilot', 'Snapshot PPS', BLUE)]
    ax = axes(fig, 45, 12.6, 46, 27.3)
    ax.set(xlim=(-4, 104), ylim=(4.5, -.5), yticks=[], xticks=[0, 25, 50, 75, 100])
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='x', length=1.5)
    note(fig, 2, 9.5, 'Timing rule', SLATE, 7.4)
    note(fig, 36.5, 9.5, 'Pilot cells', SLATE, 7.4, 'center')
    note(fig, 68, 9.5, 'Joint success (%)', SLATE, 7.4, 'center')
    note(fig, 99.6, 9.5, 'Median', SLATE, 7.4, 'center')
    for i, (key, label, c) in enumerate(rules):
        g = hist if key == 'history' else fixed[fixed.rule == key]
        v = 100 * g.sort_values('acquisition').kept_excl_both.to_numpy()
        assert len(v) == 9
        med = np.median(v)
        yy = 12.6 + 27.3 * (i + .5) / 5
        note(fig, 2, yy, label, c, 7.6, bold=c == TEAL)
        note(fig, 36.5, yy, '4 × 15' if key == 'snapshot pilot' else '0', INK, 7.6, 'center')
        # Separate identical values vertically, preserving every measured percentage.
        if np.ptp(v) == 0:
            yyv = np.linspace(-.38, .38, len(v))
            ms = 1.9
        else:
            yyv = np.linspace(-.29, .29, len(v))
            ms = 3.6
        ax.plot(v, i + yyv, ls='none', marker='o', ms=ms, color=c, mec='white', mew=.35, alpha=.9)
        ax.plot([med, med], [i-.39, i+.39], color=INK, lw=1.15, zorder=4)
        val = np.floor(med * 10 + .500001) / 10
        note(fig, 99.6, yy, f'{val:.1f}', c, 8.3, 'center', bold=True)


def retention(fig):
    raw = pd.read_csv(LIGHT / 'ladder-rules.csv', dtype={'acquisition': str})
    a = raw[(raw.n == 50) & (raw.rule == 'historical')]
    keys = [('none', 'None'), ('generic 10 deg', '10°'), ('historical', 'History'), ('dense pilot', 'Pilot')]
    ax = axes(fig, 123, 12.6, 54, 27.3)
    ax.set(xlim=(-.55, 3.55), ylim=(-4, 106), yticks=[0, 25, 50, 75, 100])
    ax.set_xticks(range(4), [v for k, v in keys])
    ax.tick_params(axis='x', length=1.5)
    ax.set_ylabel('Reference retained (%)', fontsize=7.5)
    ax.axhline(95, ls=(0, (3, 2)), c=SLATE, lw=.65)
    for origin, x0, c, m, label in [(0, -.14, BLUE, 's', 'At mitosis'), (6, .14, TEAL, 'o', '30 min later')]:
        for i, (tol, _) in enumerate(keys):
            g = a[(a.origin == origin) & (a.tolerance == tol)]
            v = 100 * g.kept.to_numpy()
            assert len(v) == 9
            med = np.median(v)
            x = i + x0
            ax.plot([x, x], [v.min(), v.max()], c=c, lw=1)
            ax.plot(x, med, m, c=c, ms=4.5, mec='white', mew=.45, label=label if i == 0 else None)
            if origin == 0 and i <= 2:
                label_m = f'{med:.1f}%' if med < 100 else '100%'
                tx, ty = [(0.05, 19), (.7, 56), (1.84, 79)][i]
                ax.text(tx, ty, label_m, ha='left' if not i else 'center', va='center', fontsize=7.2,
                        color=BLUE, weight='bold')
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.02), ncols=2, handlelength=.95,
              handletextpad=.3, columnspacing=1.25, borderaxespad=0, fontsize=7.4)


def pilot_groups():
    """Clock-plane coordinates of the pilot neurons, one complex array per collection."""
    c = pd.read_csv(SCN / 'derived' / 'scn-plane-neuron.csv.gz')
    p = pd.read_csv(SCN / 'results' / 'planning-mean-information.csv')
    cells = c[c.part == 'pilot']
    assert len(cells) == p.n_pilot.sum() == 3038
    groups = []
    for t, n in zip(p.time, p.n_pilot):
        g = cells[cells.time == t]
        assert len(g) == n
        groups.append(g.dyn_re.to_numpy() + 1j * g.dyn_im.to_numpy())
    return p, groups


def clock_vectors():
    """Pilot table and clock means relative to the average of the 12 collection means."""
    p, groups = pilot_groups()
    mu = np.array([g.mean() for g in groups])
    mu -= mu.mean()
    perp_var = np.array([np.mean(((g-g.mean()) * np.conj(1j*m/abs(m))).real**2)
                         for g, m in zip(groups, mu)])
    np.testing.assert_allclose(4 * np.abs(mu)**2 / perp_var, p.p_cell, rtol=1e-9)
    ref = pd.read_csv(Path(__file__).with_name('data')/'Figure-06c-SCN.csv')
    np.testing.assert_allclose(mu,ref.mean_x_relative_to_pilot_origin.to_numpy() +
                               1j*ref.mean_y_relative_to_pilot_origin.to_numpy(),atol=1e-10)
    np.testing.assert_allclose(np.abs(mu),ref.radius,atol=1e-10)
    return p, mu


def scn_plot(fig):
    p, mu = clock_vectors()
    spread = [np.cov(g.real, g.imag) for g in pilot_groups()[1]]
    w, t = p.p_cell.to_numpy(), p.time.to_numpy()
    vals = pd.read_csv(SCN / 'results' / 'design-replays.csv.gz')
    df = vals[(vals.signal == 'mean') & (vals.tolerance == 'declared') & (vals.K == 3)]
    x0, width, yp = 22.5, 83.4, 59.4
    centers = x0 + (np.arange(12) + .5) * width/12
    selected = [int(v) for v in TRIPLES[0][0].split('-')]
    note(fig, 2, yp + 9, 'Clock mean\nand 95% region\n(200 neurons)', SLATE, 7.2, linespacing=1.15)
    covers = []
    for i, (x, z, cov, time) in enumerate(zip(centers, mu, spread, t)):
        # Staggered circular frames share one scale (radius 0.85 in the clock plane).
        # The ellipse is the normal 95% region for the mean of 200 neurons.
        y = yp + 11 * (i % 2)
        fig.add_artist(Line2D([x/180]*2, [1-(y+6)/H, 1-80.4/H], color='#C3D0D6', lw=.6, transform=fig.transFigure, zorder=-2))
        ax = axes(fig, x - 6.2, y - 6.2, 12.4, 12.4)
        ax.set(xlim=(-.86, .86), ylim=(-.86, .86))
        ax.axis('off')
        color = TEAL if time in selected else INK
        ax.add_patch(Circle((0, 0), .85, fc=MINT if time in selected else '#f2f6f8', ec='#afc2c8', lw=.5))
        values, vectors = np.linalg.eigh(cov / 200)
        region = Ellipse((z.real, z.imag), *(2 * np.sqrt(5.991464547 * values[::-1])),
                         angle=np.degrees(np.arctan2(*vectors[::-1, 1])))
        centre = np.array([z.real, z.imag])
        inside = centre @ np.linalg.solve(cov / 200, centre) < 5.991464547
        if inside:
            covers.append(int(time))
        tint = ORANGE if inside else GOLD
        region.set(fc=mpl.colors.to_rgba(tint, .34), ec=tint, lw=.7, zorder=3)
        ax.add_patch(region)
        ax.plot([0, z.real], [0, z.imag], lw=1.4, color=color, zorder=4, solid_capstyle='round')
        ax.plot(0, 0, 'o', ms=2, mew=0, color=color, zorder=4)
        ax.plot(z.real, z.imag, 'o', ms=3.1, color=color, zorder=5)
    assert covers == UNRESOLVED
    ax = axes(fig, x0, 80.4, width, 18)
    ax.set_yscale('log')
    ax.set(xlim=(12, 60), ylim=(.001, 2.5), xticks=t, yticks=[.001, .01, .1, 1])
    ax.minorticks_off()
    ax.set_yticklabels(['0.001', '0.01', '0.1', '1'])
    ax.tick_params(length=1.6, labelsize=7.2, pad=1.8)
    note(fig, 6.6, 89.4, 'Information\nper neuron', INK, 7.4, 'center', rotation=90)
    note(fig, 2, 100.73, 'CT', SLATE, 7.5)
    for tt in selected:
        ax.axvspan(tt - 2.02, tt + 2.02, fc=MINT, lw=0)
    ax.plot(t, w, color=SLATE, lw=.9)
    for tt, weight in zip(t, w):
        c = TEAL if tt in selected else SLATE
        ax.plot(tt, weight, 'o', ms=4.7 if tt in selected else 3.5, color=c, mec='white', mew=.4)
    factor = w.max()/w.min()
    ax.text(43.8, .0105, f'{factor:.0f}× range', ha='center', va='center', color=INK, fontsize=7.5,
            weight='bold', bbox=dict(fc='white', ec='none', pad=.6))
    note(fig, 111.8, 99.42, 'Success\nat 200', SLATE, 7.2, 'center')
    plans = axes(fig, x0, 103.6, width, 21)
    plans.set(xlim=(12, 60), ylim=(3.5, -.5))
    plans.axis('off')
    for j, (s, name, color, marker) in enumerate(TRIPLES):
        xs = [int(v) for v in s.split('-')]
        yy = 103.6 + (j+.5)*21/4
        note(fig, 2, yy, name, color, 7.5, bold=(j == 0))
        plans.plot(t, [j]*12, 'o-', color='#B3C2CA', ms=2, mew=0, lw=.7)
        plans.plot(xs, [j]*3, marker=marker, ms=5.8, mec='white', mew=.45, color=color, ls='none')
        rate = 100 * df[(df.n == 200) & (df.schedule == s)]['observed excl all'].item()
        note(fig, 111.8, yy, f'{rate:.1f}%', color, 7.6, 'center', bold=True)
    return df


def scn_budgets(fig, df):
    ax = axes(fig, 132.5, 56, 44.5, 58)
    ax.set_xscale('log')
    ax.set(xlim=(21, 480), ylim=(-5, 106), yticks=[0, 25, 50, 75, 100])
    ax.set_xticks([25, 50, 100, 200, 400], ['25', '50', '100', '200', '400'])
    ax.minorticks_off()
    ax.axvspan(180, 220, color=MINT, lw=0)
    # The two unweighted optima have the same zero result at every budget.
    unweighted = df[df.schedule.isin([TRIPLES[2][0], TRIPLES[3][0]])]
    assert len(unweighted) == 10 and unweighted['observed excl all'].eq(0).all()
    groups = [*TRIPLES[:2], (TRIPLES[2][0], 'Both unweighted', ORANGE, 'D')]
    for i, (s, name, color, marker) in enumerate(groups):
        g = df[df.schedule == s].sort_values('n')
        x = g.n
        y = g['observed excl all'] * 100
        ax.plot(x, y, color=color, marker=marker, ms=[4.6, 4.2, 5.1][i],
                mfc=color if i < 2 else 'white', mew=.5 if i < 2 else .85,
                mec='white' if i < 2 else ORANGE, label=name, lw=[1.5, 1.35, 1.15][i],
                ls=['-', (0, (3, 2)), (0, (1.25, 1.3))][i], zorder=5-i)
    ax.set_xlabel('Neurons per collection')
    ax.set_ylabel('Four-rival success (%)')
    ax.legend(loc='upper left', bbox_to_anchor=(.005, 1.005), fontsize=7.2, handletextpad=.4,
              handlelength=1.25, borderaxespad=.08, labelspacing=.28)


def comparisons(fig):
    raw = pd.read_csv(LIGHT / 'rule-comparison.csv')
    settings = dict.fromkeys(raw.setting)
    order = [(5, 'Four-visit simulation'), (4, 'RPE1-based simulation'), (0, 'RPE1 imaging'),
             (1, 'RPE1 + palbociclib'), (2, 'Mouse SCN Drop-seq'), (3, 'RPE1 scEU-seq')]
    ax = axes(fig, 45, 134.4, 101, 34.1)
    ax.set(xlim=(-2, 102), ylim=(5.51, -.52), yticks=[], xticks=[0, 25, 50, 75, 100])
    ax.spines['left'].set_visible(False)
    ax.tick_params(length=1.7, pad=1.8)
    markers = [Line2D([], [], color=c, ls='none', marker=m, ms=4.1, label=label)
               for c, m, label in [(SLATE, 's', 'Equal'), (TEAL, 'o', 'PPS designs')]]
    markers += [Line2D([], [], color=ORANGE, lw=1.7, ms=5, marker='|', mew=1., label='Tied on the unweighted criterion')]
    fig.legend(handles=markers, loc='center', bbox_to_anchor=(104/180, 1-129.6/H), ncols=3,
               handlelength=1.22, handletextpad=.38, columnspacing=1.12, fontsize=7.4)
    note(fig, 162.4, 129.6, 'PPS range', TEAL, 7.5, 'center', True)
    for j, (idx, label) in enumerate(order):
        g = raw[(raw.setting == list(settings)[idx]) & (raw.plotted_in_6e == 1)]
        methods = g[g.family.isin(['PPS', 'Forecast'])].success_percent.to_numpy()
        ties = g[g.family == 'weight-blind twin']
        equal = g[g.family == 'equal'].success_percent.item()
        yy = 134.4 + (j+.52) * 34.1 / 6.03
        note(fig, 2, yy, label, INK, 7.6)
        if j in [1, 3, 5]:
            ax.axhspan(j-.47, j+.47, color='#f1f6f7', lw=0)
        for k, (_, part) in enumerate(ties.groupby('tie_group', sort=False)):
            values = part.success_percent
            y = j + .08 + k * .24
            ax.plot([values.min(), values.max()], [y, y], color=ORANGE, alpha=.42, lw=1.85)
            ax.plot(values, [y] * len(values), ls='none', color=ORANGE, marker='|', ms=3.3, mew=1.1)
            if np.isclose(np.ptp(values), 83.35):
                ax.text(values.max() + 1.2, y + .02, '83.4 points', ha='left', va='center', fontsize=7, color=ORANGE,
                        weight='bold')
        y = j - .19
        ax.plot(equal, y, 's', color=SLATE, ms=3.9, mec='white', mew=.4)
        ax.plot([min(methods), max(methods)], [y, y], color=TEAL, lw=1.25)
        ax.plot(methods, [y]*len(methods), 'o', color=TEAL, ms=4.25, mec='white', mew=.38)
        label = f'{min(methods):.2f}–{max(methods):.2f}%' if np.ptp(methods) > 0 else (
            f'{min(methods):.2f}'.rstrip('0').rstrip('.') + '%')
        note(fig, 162.4, yy, label, TEAL, 7.6, 'center', True)


def main():
    fig = canvas(H)
    panel(fig, 1.5, 3.7, 'a', 'Planning three RPE1 collections')
    ladder(fig)
    panel(fig, 108.5, 3.7, 'b', 'Tolerance for axis curvature')
    retention(fig)
    panel(fig, 1.5, 49, 'c', 'Mouse SCN clock phase and sampling precision')
    df = scn_plot(fig)
    panel(fig, 118.5, 49, 'd', 'Three SCN collections')
    scn_budgets(fig, df)
    panel(fig, 1.5, 129.6, 'e', 'Success in six settings (%)')
    comparisons(fig)
    save(fig, 6)


if __name__ == '__main__':
    main()
