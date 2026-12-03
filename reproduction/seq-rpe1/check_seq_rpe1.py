"""Check the RPE1 sequencing analysis from its compact inputs and stored results.

Recomputes, from derived/ and the live-imaging labels (no download needed):
  1. derived inputs: cell count, halves, gene list, published position scale;
  2. raw files against data-checksums.csv (only if data/ is present);
  3. cycle coordinates (steady-state mapping, G1/S landmark, phase-composition check);
  4. the transcriptome-only plane and its agreement with the FUCCI order;
  5. gold-standard dense rates of the main avatar cohorts in all planes;
  6. the planned middle visit and predicted success for one setting (same Monte Carlo seed);
  7. the first 256 destructive replays of every schedule at n = 50 (expression plane, both
     tolerances), event by event, and that no sequenced cell or track is used twice;
  8. that the pilot, gold-standard and destructive track parts are disjoint.

    python -I check_seq_rpe1.py
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import avatar_core as ac  # noqa: E402
import seqcommon as sc  # noqa: E402

FAILURES = []


def check(condition, message):
    print(("ok    " if condition else "FAIL  ") + message)
    if not condition:
        FAILURES.append(message)


def main():
    cells = sc.load_cells()
    counts, genes = sc.load_cc()
    check(len(cells) == 5422, "5,422 sequenced cells")
    check(dict(cells.half.value_counts()) == {"A": 2736, "B": 2686}, "hashed halves 2,736 / 2,686")
    check(len(genes) == 94 and (genes.set == "S").sum() + (genes.set == "G2M").sum() == 94, "94 of 97 cell-cycle genes")
    check(np.allclose(cells.relative_position, cells.position / 300), "published relative position = position/300")

    data = HERE / "data"
    if data.exists():
        rows = pd.read_csv(HERE / "data-checksums.csv")
        for _, r in rows.iterrows():
            path = data / r.file
            if r.file == "hgnc_complete_set.txt" or not path.exists():
                continue
            check(hashlib.sha256(path.read_bytes()).hexdigest() == r.sha256, f"checksum {r.file}")
    else:
        print("skip  raw-data checksums (data/ not present; the analysis runs from derived/)")

    coords = pd.read_csv(sc.DERIVED / "cycle-coordinates.csv.gz")
    era = sc.era_fraction(cells.position.to_numpy(), cells.cell.tolist(), sc.reference_mask(cells))
    check(np.max(np.abs(era - coords.era_fraction)) < 1e-6, "steady-state cycle fractions recomputed")
    import cycle_coordinate as cyc
    mark, _ = cyc.landmark(cells)
    stored = pd.read_csv(sc.RESULTS / "cycle-coordinate-checks.csv").set_index("quantity")["value"]
    check(mark == stored["G1/S landmark (published position)"], f"G1/S landmark at position {mark}")
    share = float((cells.position[sc.reference_mask(cells)] < mark).mean())
    check(abs(share - stored["sequenced, pulse plates: share before the landmark"]) < 1e-12,
          f"pulse plates: {share:.3f} of cells before the landmark")
    live = pd.read_csv(sc.DERIVED / "live-durations.csv.gz", dtype={"track": str, "acquisition": str})
    lam = cyc.growth_rate(live.cycle_h.to_numpy())
    predicted = 2 * (1 - np.mean(np.exp(-lam * live.g1_h)))
    check(abs(predicted - stored["balanced growth: predicted share before the landmark"]) < 1e-9,
          f"balanced growth predicts {predicted:.3f} before the landmark")

    logx = sc.log_expression(counts.iloc[:, 1:].to_numpy(), cells.umi.to_numpy())
    plane = sc.Plane(logx, (genes.set == "S").to_numpy())
    z = plane.project(logx)
    pc = pd.read_csv(sc.DERIVED / "plane-coordinates.csv.gz")
    check(np.max(np.abs(z.real - pc.x)) < 1e-5 and np.max(np.abs(z.imag - pc.y)) < 1e-5, "expression plane recomputed")
    agree = pd.read_csv(sc.RESULTS / "plane-agreement.csv")
    import plane as plane_script
    for coordinate, values in (("published position", cells.relative_position.to_numpy()),
                               ("steady-state age fraction", coords.era_fraction.to_numpy())):
        got = plane_script.agreement(np.angle(z), values)
        row = agree[(agree.variant == "main") & (agree.coordinate == coordinate)].iloc[0]
        check(abs(got["circular_correlation"] - row.circular_correlation) < 1e-6 and
              abs(got["resultant"] - row.resultant) < 1e-6,
              f"plane agreement ({coordinate}): r = {got['circular_correlation']:.3f}, R = {got['resultant']:.3f}")

    parts = ac.load_tracks()
    ids = [set(parts[p].ids) for p in ("pilot", "gold", "destructive")]
    check(not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]) and sum(map(len, ids)) == 5546,
          "pilot, gold-standard and destructive tracks are disjoint and cover 5,546 tracks")
    pool = ac.Pool("era", "all")
    summary = pd.read_csv(sc.RESULTS / "avatar-summary.csv")
    for window, origin in sc.WINDOWS.items():
        tracks = parts["gold"].subset(parts["gold"].frames >= origin + sc.WINDOW)
        prof, _ = ac.cohort_profiles(tracks, pool, origin)
        for plane_name in ("expression", "seq-FUCCI", "live FUCCI"):
            rate = ac.dense_rate(ac.stack(prof[plane_name]))
            row = summary[(summary.mapping == "era") & (summary["pool"] == "all") & (summary.window == window) &
                          (summary.part == "gold") & (summary.plane == plane_name)].iloc[0]
            check(abs(rate - row.rate_deg_h) < 1e-9, f"gold rate {window} {plane_name}: {rate:.2f} deg/h")

    # 6. planning for one setting, same Monte Carlo draws as avatars.py
    import avatars as av
    dest = sc.dest()
    tracks = parts["pilot"].subset(parts["pilot"].frames >= sc.WINDOWS["W1"] + sc.WINDOW)
    prof, _ = ac.cohort_profiles(tracks, pool, sc.WINDOWS["W1"])
    pilot = ac.stack(prof["expression"])
    truth = ac.dense_rate(pilot)
    normals = np.random.default_rng(sc.seed(4, 0, 0, 0)).standard_normal((av.MC, 3, 2))
    n = 100
    declared = {m: dest.required_tolerance(pilot["axis"], (0, m, 72), truth) for m in av.MIDDLE}
    score = {m: (round(float(ac.gaussian_events(pilot["moment"], pilot["cov"], (0, m, 72), n, truth, normals,
                                                declared[m])[3]), 3), ac.psi_per_cell(pilot["info"], (0, m, 72)))
             for m in av.MIDDLE}
    middle = max(av.MIDDLE, key=lambda m: score[m])
    pred = pd.read_csv(sc.RESULTS / "predictions.csv")
    row = pred[(pred.mapping == "era") & (pred["pool"] == "all") & (pred.window == "W1") & (pred.plane == "expression") &
               (pred.schedule == "planned") & (pred.n == n) & (pred.tolerance == "declared")].iloc[0]
    check(middle == row.middle_frame, f"planned middle visit at n = 100: window frame {middle}")
    p = ac.gaussian_events(pilot["moment"], pilot["cov"], (0, middle, 72), n, truth, normals, declared[middle])[3]
    check(abs(p - row.pred_kept_excl_both) < 1e-12, f"predicted success at n = 100: {p:.3f}")

    # 7. first 256 replays at n = 50, every schedule, expression plane
    import replays as rp
    stored = pd.read_csv(sc.RESULTS / "replay-trials-expression.csv.gz")
    gold = rp.gold_rates(parts, pool, "era")
    window, origin = "W1", sc.WINDOWS["W1"]
    tracks = parts["destructive"].subset(parts["destructive"].frames >= origin + sc.WINDOW)
    n, trials = 50, 256
    idx = dest.destructive_draws(np.random.default_rng(sc.seed(5, 0, 0, n)), len(tracks.ids), trials, n)
    check(all(len(np.unique(row)) == 3 * n for row in idx.reshape(trials, -1)), "no track drawn twice within a replay")
    schedules = dict(sc.SCHEDULES)
    plan = pred[(pred.mapping == "era") & (pred["pool"] == "all") & (pred.window == window) &
                (pred.plane == "expression") & (pred.schedule == "planned") & (pred.n == n) & (pred.tolerance == "none")]
    schedules["planned"] = (0, int(plan.middle_frame.iloc[0]), 72)
    for name, frames in schedules.items():
        tol = pred[(pred.mapping == "era") & (pred["pool"] == "all") & (pred.window == window) &
                   (pred.plane == "expression") & (pred.schedule == name) & (pred.n == n) &
                   (pred.tolerance == "declared") & (pred.middle_frame == frames[1])].tolerance_deg.iloc[0]
        out, _ = rp.replay_setting(tracks, pool, "era", origin, frames, idx, ("expression",),
                                   {"expression": gold[(window, "expression")]}, {"expression": float(tol)})
        for label in ("none", "declared"):
            bits = out[("expression", label)][0].astype(int) @ np.array([1, 2, 4, 8])
            ref = stored[(stored.window == window) & (stored.schedule == name) & (stored.n == n) &
                         (stored.tolerance == label)].sort_values("trial").bits.to_numpy()[:trials]
            check(np.array_equal(bits, ref), f"replays reproduced: {name}, tolerance {label} ({trials} of 2,000)")
    k = ac.kappa()
    targets = np.concatenate([tracks.coordinate(origin + f, "era", k)[idx[:, s, :]] for s, f in enumerate((0, 36, 72))], axis=1)
    match = ac.greedy_match(pool.coordinate, np.ascontiguousarray(targets))
    check(all(len(np.unique(row)) == 3 * n for row in match), "no sequenced cell used twice within a replay")

    print(f"\n{'ALL CHECKS PASSED' if not FAILURES else f'{len(FAILURES)} CHECK(S) FAILED'}")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
