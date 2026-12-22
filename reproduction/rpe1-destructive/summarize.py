"""Collect the key numbers for the destructive-replay analyses.

    python summarize.py      # writes results/key-numbers.md
"""
import numpy as np

import common as cm


def pct(x):
    return f"{100 * x:.1f}%"


def f(r, k):
    return float(r[k])


def part1(lines):
    s = cm.read_csv(cm.RESULTS / "destructive-summary.csv")
    halves = [r for r in s if r["population"].startswith("0303-A/B")]
    arch = next(r for r in halves if r["protocol"] == "replacement-n100" and r["origin"] == "6" and r["schedule"] == "shifted")
    lines.append("## Part 1: disjoint-track destructive replays and the with-replacement protocol")
    lines.append(f"- With-replacement replay of Supplementary Note 6 reproduced: kept {arch['kept']}, kept & +60 excluded {arch['kept_excl_up']}, "
                 f"kept & both excluded {arch['kept_excl_both']} of {arch['trials']} (shifted, origin 6, 100 draws).")
    lines.append(f"- With-replacement protocol reuse (100 draws from 179 tracks): {f(arch, 'mean_distinct_tracks_per_visit'):.1f} distinct "
                 f"tracks per visit, {f(arch, 'mean_tracks_shared_by_two_visits'):.1f} tracks shared by two visits.")
    pairs = {}
    for r in s:
        if r["population"].startswith("0303-A/B"):
            continue
        pairs.setdefault((r["population"], r["origin"], r["n"], r["schedule"]), {})[r["protocol"]] = r
    for event in ("kept", "kept_excl_up", "kept_excl_both", "alias"):
        key = "alias_rate" if event == "alias" else f"{event}_rate"
        d = np.array([f(p["destructive"], key) - f(p["replacement"], key) for p in pairs.values()])
        lines.append(f"- Destructive minus with-replacement, {event}: median {100 * np.median(d):+.1f} points, "
                     f"median |d| {100 * np.median(np.abs(d)):.1f}, max |d| {100 * np.max(np.abs(d)):.1f} "
                     f"({len(d)} population x origin x budget x schedule settings).")
    for origin in ("6", "0"):
        for schedule in ("equal", "shifted"):
            sel = [r for r in s if r["population"] in cm.ACQUISITIONS and r["origin"] == origin and r["n"] == "50"
                   and r["protocol"] == "destructive" and r["schedule"] == schedule]
            def rng(key):
                v = np.array([f(r, key) for r in sel])
                return f"median {pct(np.median(v))} [{pct(v.min())}-{pct(v.max())}]"
            lines.append(f"- 9 acquisitions, origin {origin}, n=50, destructive, {schedule}: kept {rng('kept_rate')}; "
                         f"+60 excluded {rng('kept_excl_up_rate')}; both {rng('kept_excl_both_rate')}; "
                         f"point-estimate alias errors {rng('alias_rate')}.")
    pooled = [r for r in s if r["population"] == "pooled" and r["protocol"] == "destructive"]
    for r in pooled:
        lines.append(f"- Pooled 5,188 tracks, origin {r['origin']}, n=100, {r['schedule']}: kept {pct(f(r, 'kept_rate'))}, "
                     f"+60 excluded {pct(f(r, 'kept_excl_up_rate'))}, both {pct(f(r, 'kept_excl_both_rate'))}, "
                     f"alias errors {pct(f(r, 'alias_rate'))}.")
    for r in cm.read_csv(cm.RESULTS / "apls-check.csv"):
        lines.append(f"- APLS vs periodogram ({r['schedule']}, {r['trials']} pooled replays): within 1 deg/h in "
                     f"{r['within_1_deg_h']}; alias errors {r['periodogram_alias_errors']} vs {r['apls_alias_errors']}.")


def part2(lines):
    s = cm.read_csv(cm.RESULTS / "sync-error-summary.csv")
    lines.append("\n## Part 2: synchronization error (pooled cohort, n = 100, destructive)")
    for r in s:
        lines.append(f"- origin {r['origin']}, window {r['jitter_min']} min, {r['schedule']} (middle {r['middle_frame']}): "
                     f"dense reference slope {f(r, 'gold_slope_deg_h'):.2f} deg/h, gaps {f(r, 'gold_gap_v1'):.2f}/{f(r, 'gold_gap_v2'):.2f}/"
                     f"{f(r, 'gold_gap_v3'):.2f}, curvature {f(r, 'gold_curvature_deg'):.1f} deg, pilot Psi {f(r, 'pilot_psi_min'):.0f}, "
                     f"pilot tolerance {f(r, 'pilot_tolerance_deg'):.1f} deg | kept {pct(f(r, 'obs_kept_rate'))} "
                     f"(Gaussian {pct(f(r, 'pred_kept'))}, pilot replay {pct(f(r, 'pred_kept_empirical'))}), "
                     f"+60 {pct(f(r, 'obs_kept_excl_up_rate'))} (G {pct(f(r, 'pred_kept_excl_up'))}, "
                     f"R {pct(f(r, 'pred_kept_excl_up_empirical'))}), both {pct(f(r, 'obs_kept_excl_both_rate'))} "
                     f"(G {pct(f(r, 'pred_kept_excl_both'))}, R {pct(f(r, 'pred_kept_excl_both_empirical'))}).")


def part3(lines):
    rows = cm.read_csv(cm.RESULTS / "prospective-predictions.csv")
    lines.append("\n## Part 3: held-out prediction across nine acquisitions (n = 50)")
    for origin in ("6", "0"):
        for schedule in ("equal", "shifted", "window-early", "window-late", "planned"):
            sel = [r for r in rows if r["origin"] == origin and r["n"] == "50" and r["schedule"] == schedule]
            def rng(key):
                v = np.array([f(r, key) for r in sel])
                return f"{pct(np.median(v))} [{pct(v.min())}-{pct(v.max())}]"
            mids = sorted(int(r["middle_frame"]) for r in sel)
            lines.append(f"- origin {origin}, {schedule} (middle frames {mids}): kept {rng('obs_kept_rate')}, "
                         f"+60 {rng('obs_kept_excl_up_rate')}, both {rng('obs_kept_excl_both_rate')}, "
                         f"alias errors {rng('obs_alias_rate')}.")
    for r in cm.read_csv(cm.RESULTS / "prospective-schedule-contrasts.csv"):
        if r["event"] in ("kept_excl_both", "kept_excl_up"):
            lines.append(f"- origin {r['origin']}, {r['event']}: planned minus {r['planned_minus']}: median "
                         f"{100 * f(r, 'median_difference'):+.1f} points [{100 * f(r, 'min_difference'):+.1f}, "
                         f"{100 * f(r, 'max_difference'):+.1f}], planned better in {r['planned_better']}/9, "
                         f"sign-test p = {f(r, 'sign_test_p'):.3f}.")
    for r in cm.read_csv(cm.RESULTS / "prospective-calibration.csv"):
        if r["subset"] in ("n=50, schedules other than equal", "n=100"):
            lines.append(f"- calibration [{r['subset']}, {r['event']}, {r['predictor']}]: slope {f(r, 'calibration_slope'):.2f} "
                         f"[{f(r, 'slope_low'):.2f}, {f(r, 'slope_high'):.2f}], intercept {f(r, 'calibration_intercept'):+.2f}, "
                         f"MAE {100 * f(r, 'mean_abs_error'):.1f} points, within 90% PI {pct(f(r, 'within_predictive_interval'))}.")
    # Pooled tolerance logic across schedules and origins, clustered by acquisition.
    sel = [r for r in rows if r["n"] == "50" and r["schedule"] != "equal"]
    margin = np.array([f(r, "overlap_threshold_deg") - f(r, "pilot_tolerance_deg") for r in sel])
    success = np.array([f(r, "obs_kept_excl_both_rate") for r in sel])
    acq = np.array([r["acquisition"] for r in sel])
    def stat(m, s):
        pos, neg = s[m > 0], s[m <= 0]
        return (np.median(pos) if len(pos) else np.nan) - (np.median(neg) if len(neg) else np.nan)
    rng = np.random.default_rng(cm.seed(9, 1))
    boot = []
    names = np.unique(acq)
    for _ in range(4000):
        pick = rng.choice(names, size=len(names))
        idx = np.concatenate([np.flatnonzero(acq == a) for a in pick])
        boot.append(stat(margin[idx], success[idx]))
    boot = np.array(boot)
    lines.append(f"- pooled tolerance logic (72 combinations, 4 schedules x 2 origins x 9 acquisitions): pilot margin > 0 in "
                 f"{int(np.sum(margin > 0))}; median both-exclusion {pct(np.median(success[margin > 0]))} vs "
                 f"{pct(np.median(success[margin <= 0]))}; difference {100 * stat(margin, success):.1f} points, "
                 f"acquisition-cluster 95% interval [{100 * np.nanquantile(boot, .025):.1f}, {100 * np.nanquantile(boot, .975):.1f}].")
    for r in cm.read_csv(cm.RESULTS / "prospective-tolerance-logic.csv"):
        lines.append(f"- tolerance logic origin {r['origin']} {r['schedule']} {r['event']}: Spearman {f(r, 'spearman_margin_vs_success'):+.2f}, "
                     f"exact p = {f(r, 'exact_permutation_p'):.3f}, pilot within threshold in {r['n_pilot_within_threshold']}/9.")


def part4(lines):
    rows = cm.read_csv(cm.RESULTS / "calibrated-summary.csv")
    lines.append("\n## Part 4: calibrated sets")
    for r in rows:
        if r["population"] in ("0303-A/B (split halves)", "pooled") and r["schedule"] != "equal":
            lines.append(f"- {r['population']} {r['protocol']} n={r['n']} origin {r['origin']} {r['schedule']} {r['arcs']} "
                         f"{r['data']} tol={r['tolerance']}({f(r, 'tolerance_deg'):.1f} deg): kept {pct(f(r, 'kept_rate'))}, "
                         f"+60 {pct(f(r, 'kept_excl_up_rate'))}, both {pct(f(r, 'kept_excl_both_rate'))}, "
                         f"median half-width {f(r, 'median_halfwidth_deg'):.1f} deg.")
    acq = [r for r in rows if r["population"] in cm.ACQUISITIONS]
    for origin in ("6", "0"):
        for schedule in ("shifted", "planned"):
            for arcs in ("wald", "bootstrap"):
                for data in ("observed", "aligned"):
                    for tol in ("none", "declared"):
                        sel = [r for r in acq if r["origin"] == origin and r["schedule"] == schedule and r["arcs"] == arcs
                               and r["data"] == data and r["tolerance"] == tol]
                        k = np.array([f(r, "kept_rate") for r in sel])
                        b = np.array([f(r, "kept_excl_both_rate") for r in sel])
                        lines.append(f"- 9 acquisitions n=50 origin {origin} {schedule} {arcs} {data} tol={tol}: kept median "
                                     f"{pct(np.median(k))} [{pct(k.min())}-{pct(k.max())}], both median {pct(np.median(b))} "
                                     f"[{pct(b.min())}-{pct(b.max())}].")


if __name__ == "__main__":
    lines = ["# Key numbers (generated by summarize.py)\n"]
    part1(lines)
    part2(lines)
    part3(lines)
    part4(lines)
    (cm.RESULTS / "key-numbers.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
