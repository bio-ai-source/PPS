"""Supplementary Fig. 2. Matched RPE1 acquisitions and fixed-budget clock studies."""
from style import *
from matplotlib.lines import Line2D

HERE = ROOT / 'extended-analyses' / 'fixed-budget'
H = 114
# Keep the supplementary legend colours and marker meanings unchanged.
PPS, ALLOC, LOCAL, EQUAL, BROAD = '#1565A8', '#1B9474', '#D15329', '#444E59', '#6F7D8A'


def note(fig, x, y, label, c=INK, size=7.5, ha='left', bold=False):
    fig.text(x / 180, 1 - y / H, label, ha=ha, va='center', color=c,
             fontsize=size, weight='bold' if bold else 'normal')


def schedule_panels(fig):
    d = pd.read_csv(HERE / 'rpe-folds.csv', dtype={'acquisition': str})
    d = d[(d['split'] == 'acquisition') & (d.budget == 150)]

    def arm(start, shape, rule):
        a = d[(d.start_min == start) & (d['shape'] == shape) & (d.rule == rule)].sort_values('acquisition')
        assert len(a) == 9 and a.acquisition.nunique() == 9
        return a

    early = arm(30, 0, 'Early quarter')
    a = [arm(30, 0, 'Forecast, equal counts'), arm(30, 0, 'Weighted window, joint'),
         arm(30, 0, 'Late quarter, middle-heavy'), arm(30, 0, 'Joint forecast')]
    b = [arm(0, 0, 'Joint forecast'), arm(0, 1, 'Late quarter, middle-heavy'), arm(0, 1, 'Joint forecast')]

    for x0, groups, labels in [
        (0, a, ['Equal-count\nPPS forecast', 'Weighted\nwindow', 'Late quarter\n38/75/37', 'Joint PPS\nforecast']),
        (90, b, ['PPS forecast\nstraight line', 'Late quarter\ncurvature corrected', 'PPS forecast\ncurvature corrected'])]:
        ax = axes(fig, x0+13, 9.6, 74, 26.5)
        pts = np.array([g.joint.to_numpy() for g in groups]) * 100
        x = np.arange(len(groups))
        for g in groups:
            assert (g.acquisition.to_numpy() == early.acquisition.to_numpy()).all()
        ax.set(xlim=(-.5, len(x)-.5), ylim=(-3, 108), yticks=[0, 25, 50, 75, 100])
        ax.set_ylabel('Joint success (%)', fontsize=7.7)
        ax.set_xticks(x, labels)
        ax.tick_params(axis='x', length=0, pad=2.2)
        ax.grid(axis='y', lw=.45)
        ax.plot(x, pts, lw=.73, color='#a6bac9', alpha=.82)
        ax.scatter(np.repeat(x, 9), pts.ravel(), facecolor='white', edgecolor=EQUAL,
                   lw=.65, s=14, zorder=3)
        medians = np.median(pts, axis=1)
        ax.scatter(x, medians, marker='D', color=PPS, edgecolor='white', lw=.55, s=27, zorder=4)
        for i, (v, g) in enumerate(zip(medians, groups)):
            cells = np.array([list(map(int, val.split())) for val in g.cell_counts])
            assert np.all(cells.sum(axis=1) == 150)
            mid = cells[:, 1]
            count = str(mid.min()) if np.ptp(mid) == 0 else f'{mid.min()}–{mid.max()}'
            xx = x0 + 13 + (i+.5) * 74 / len(groups)
            note(fig, xx, 48, count, INK, 7.6, 'center')
            note(fig, xx, 53.3, f'{np.floor(10*v+.500001)/10:.1f}%', PPS, 8.5, 'center', True)
        note(fig, x0+1.8, 48, 'Cells¹', SLATE, 7.3)
        note(fig, x0+1.8, 53.3, 'Median', PPS, 7.3)
    note(fig, 1.8, 58.2, '¹ Cells at the middle collection, with the range across nine acquisitions when counts vary.', SLATE, 7.1)


def scn_panel(fig):
    scn = pd.read_csv(HERE / 'scn-designs.csv').query('budget == 600').set_index('rule')
    models = [('Named-rival PPS, equal counts', 'Named PPS', EQUAL),
              ('Broad-band PPS, equal counts', 'Band PPS', BROAD),
              ('Combined analytic PPS', 'Allocated PPS', ALLOC),
              ('Combined forecast, equal counts', 'PPS forecast', PPS)]
    note(fig, 2, 70.5, 'Design', SLATE)
    note(fig, 47, 70.5, 'Cells per visit by CT', SLATE, 7.5, 'center')
    note(fig, 80, 70.5, 'Combined', SLATE, 7.5, 'center')
    ax = axes(fig, 27.5, 73, 43.5, 35)
    ax.set(xlim=(11, 57), ylim=(3.5, -.5), yticks=[])
    ax.set_xticks([14, 18, 42, 54])
    ax.tick_params(axis='x', length=1.6, pad=1.9, labelsize=7.4)
    ax.spines['left'].set_visible(False)
    ax.grid(axis='x')
    for j, (rule, name, color) in enumerate(models):
        r = scn.loc[rule]
        ct = np.array(list(map(int, r.circadian_times.split())))
        counts = np.array(list(map(int, r.cell_counts.split())))
        rate = 100 * r.named_and_localized_4
        assert counts.sum() == 600 and len(ct) == 3
        y = 73 + (j + .5) * 35/4
        note(fig, 2, y, name, color, 7.4, bold=j==3)
        note(fig, 80, y, f'{rate:.1f}%', color if j!=1 else EQUAL, 8.4, 'center', True)
        ax.plot(ct, [j-.13]*3, lw=.88, color=color, zorder=1)
        ax.scatter(ct, [j-.13]*3, s=counts/6, color=color, ec='white', lw=.45, zorder=2)
        for tt, n in zip(ct, counts):
            xo = -.72 if j == 0 and tt == 14 else .72 if j == 0 and tt == 18 else 0
            ax.text(tt+xo, j+.23, str(n), ha='center', va='center', fontsize=7.1, color=INK)
    note(fig, 2, 110.9, 'Circadian time', SLATE, 7.2)


def liver_panel(fig):
    s = pd.read_csv(HERE / 'liver-summary.csv').query("readout == 'Clock plane'").set_index(['rule', 'budget'])
    f = pd.read_csv(HERE / 'liver-folds.csv').query("readout == 'Clock plane' and budget == 300")
    pairs = f.pivot(index='fold', columns='rule', values='joint_exclude_distant')
    gain = 100 * (pairs['Distant forecast'] - pairs['Equal-count PPS'])
    assert len(gain)==36 and (gain>0).sum()==35
    rules = [('Local Fisher', 'Local Fisher', '^', LOCAL),
             ('Equal-count PPS', 'Equal-count PPS', 'o', EQUAL),
             ('Distant forecast', 'PPS forecast', 'D', PPS)]
    ax = axes(fig, 117.5, 75, 44, 26)
    ax.set(xlim=(71, 102), ylim=(2.52, -.52), xticks=[75, 85, 95, 100], yticks=[])
    ax.grid(axis='x', lw=.5)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='x', length=1.7, pad=1.8)
    note(fig, 92, 70.5, 'Design', SLATE)
    note(fig, 139, 70.5, 'Distant-rival success (%)', SLATE, 7.5, 'center')
    for j, (rule, name, m, color) in enumerate(rules):
        vals = np.array([s.loc[(rule,n), 'joint_exclude_distant'] * 100 for n in (300, 600)])
        y = 75 + (j+.52)*26/3.04
        note(fig, 92, y, name, color, 7.45, bold=j==2)
        ax.plot(vals, [j, j], lw=1.2, color=color, zorder=2)
        for i, v in enumerate(vals):
            ax.plot(v, j, marker=m, ms=5, color=color, mec=color, mew=.95,
                    mfc='white' if i == 0 else color, zorder=3)
            note(fig, 166+9*i, y, f'{v:.1f}' if i == 0 else f'{v:.2f}', color, 7.25, 'center', j==2)
    note(fig, 166, 70.5, '300', SLATE, 7.4, 'center')
    note(fig, 175, 70.5, '600', SLATE, 7.4, 'center')
    handles = [Line2D([], [], marker='o', ms=4.2, mec=SLATE, mew=.8, ls='none', mfc=face, label=lbl)
               for face,lbl in [('white','300 cells'), (SLATE,'600 cells')]]
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(105/180, 1-104.8/H),
               ncols=2, handletextpad=.18, handlelength=.85, columnspacing=.5, fontsize=7.1)
    note(fig, 92, 110.8, f'PPS forecast vs. equal counts at 300 cells   +{gain.mean():.1f} pp, higher in 35/36 splits',
         PPS, 7.2, bold=True)


def main():
    fig = canvas(H)
    panel(fig, 1.5, 3.9, 'a', 'RPE1, 30 min after mitosis (150 cells)')
    panel(fig, 91, 3.9, 'b', 'RPE1, at mitosis (150 cells)')
    schedule_panels(fig)
    panel(fig, 1.5, 64.2, 'c', 'Mouse SCN, four rivals and ±4°/h (600 neurons)')
    panel(fig, 91, 64.2, 'd', 'Mouse liver, held-out animals')
    scn_panel(fig)
    liver_panel(fig)
    save(fig, 2)


if __name__ == '__main__':
    main()
