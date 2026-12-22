"""Part 2. External clock with synchronization error (mitotic-selection emulation).

Each track receives a release offset u ~ Uniform{0, 1, ..., W} frames, W = w / 5 min, so
that at external time tau its age is tau + u: a culture synchronized by mitotic
selection over a w-minute window and then sampled on the experimenter's clock. The
gold standard is the exact jittered population of G (every G track at every offset,
equally weighted); destructive replays give every sampled D track its own offset.
Pilot weights q_k, the minimum separation Psi over the two rivals and the predicted
success probability are recomputed from the jittered pilot P alone.

    python sync_error.py
"""
import argparse
import time

import numpy as np

import common as cm
from prospective_prediction import WINDOW_OPTIMA, Pilot, empirical_prediction, gaussian_prediction, plan

TRIALS = 5000
N = 100
JITTER_MINUTES = (0, 30, 60, 120)
MAX_W = 24
FRACTIONS = (0.2, 0.3, 0.5)
MC = 4000


def jittered(z, origin, frames_w):
    """Rows (track, offset) of the 73-frame window shifted by every offset 0..W."""
    return np.concatenate([z[:, origin + u:origin + u + cm.WINDOW] for u in range(frames_w + 1)], axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    start = time.time()
    tracks = cm.population("pooled")
    usable = cm.long_enough(tracks, sorted(tracks), max(cm.ORIGINS) + 72 + MAX_W + 1)
    pilot_ids, gold_ids, dest_ids = cm.split(usable, FRACTIONS)
    frames_needed = max(cm.ORIGINS) + 72 + MAX_W + 1
    zp, zg, zd = (cm.complex_matrix(tracks, ids, frames_needed) for ids in (pilot_ids, gold_ids, dest_ids))
    rows, replays = [], []
    for origin in cm.ORIGINS:
        for w_index, minutes in enumerate(JITTER_MINUTES):
            frames_w = minutes // 5
            gold = cm.dense_line(jittered(zg, origin, frames_w), 0)
            pilot_rows = jittered(zp, origin, frames_w)
            pilot = Pilot(pilot_rows, 0)
            rng = np.random.default_rng(cm.seed(2, origin, minutes))
            # Pilot slope uncertainty from whole-track resamples (all offsets of a track move together).
            slopes = []
            for _ in range(200):
                pick = rng.integers(len(zp), size=len(zp))
                slopes.append(cm.dense_line(jittered(zp[pick], origin, frames_w), 0)["slope"])
            slope_sd_gold = float(np.std(slopes, ddof=1)) * np.sqrt(len(pilot_ids) / len(gold_ids))
            normals = rng.standard_normal((MC, 3, 2))
            shifts = rng.standard_normal(MC)
            middle, _ = plan(pilot, N, normals, shifts, slope_sd_gold)
            schedules = dict(cm.SCHEDULES, **WINDOW_OPTIMA, planned=(0, middle, 72))
            draw_rng = np.random.default_rng(cm.seed(2, origin, minutes, 1))
            idx = cm.destructive_draws(draw_rng, len(dest_ids), TRIALS, N)
            offsets = draw_rng.integers(frames_w + 1, size=idx.shape)
            for schedule, frames in schedules.items():
                centres, radii, zk = [], [], []
                for slot, frame in enumerate(frames):
                    values = zd[idx[:, slot], origin + frame + offsets[:, slot]]
                    c, r = cm.wald_arcs(values)
                    centres.append(c)
                    radii.append(r)
                    zk.append(cm.moments(values))
                events = cm.evaluate(np.column_stack(centres), np.column_stack(radii), frames, gold["slope"])
                estimate = cm.periodogram_rate(np.column_stack(zk), frames)
                predicted = gaussian_prediction(pilot, frames, N, slope_sd_gold, normals, shifts)
                # Rows of the jittered pilot are (track, offset) pairs: uniform resampling of rows
                # draws a pilot track and a release offset, as in the destructive replays.
                empirical = empirical_prediction(pilot_rows, 0, frames, N, pilot.slope, slope_sd_gold,
                                                 np.random.default_rng(cm.seed(2, origin, minutes, 2)))
                observed = events.sum(axis=0)
                rho = gold["gap"][list(frames)]
                row = dict(origin=origin, jitter_min=minutes, schedule=schedule, middle_frame=frames[1],
                           pilot_tracks=len(pilot_ids), gold_tracks=len(gold_ids), destructive_tracks=len(dest_ids),
                           n=N, trials=TRIALS, gold_slope_deg_h=gold["slope"],
                           gold_gap_v1=rho[0], gold_gap_v2=rho[1], gold_gap_v3=rho[2],
                           pilot_q_total=float(np.sum(4 * N * pilot.gap[list(frames)]**2
                                                      / (1 - pilot.gap[list(frames)]**2))),
                           pilot_psi_min=pilot.psi_min(frames, N),
                           pilot_tolerance_deg=pilot.tolerance(frames),
                           overlap_threshold_deg=cm.overlap_threshold(frames),
                           gold_curvature_deg=float(np.max(np.abs(gold["angle"] - gold["intercept"]
                                                                  - gold["slope"] * cm.TIMES))))
                for e, p, emp, o in zip(cm.EVENTS, predicted, empirical, observed):
                    lo, hi = cm.wilson(o, TRIALS)
                    row.update({f"pred_{e}": float(p), f"pred_{e}_empirical": float(emp),
                                f"obs_{e}": int(o), f"obs_{e}_rate": o / TRIALS,
                                f"obs_{e}_low": float(lo), f"obs_{e}_high": float(hi)})
                alias = np.abs(estimate - gold["slope"]) >= 30
                row.update(obs_alias_rate=float(alias.mean()))
                rows.append(row)
                for i in range(TRIALS):
                    replays.append(dict(origin=origin, jitter_min=minutes, schedule=schedule, replay=i,
                                        **{e: int(v) for e, v in zip(cm.EVENTS, events[i])},
                                        estimate_deg_h=f"{estimate[i]:.4f}"))
            print(f"origin {origin}, jitter {minutes} min: done ({time.time() - start:.0f} s)", flush=True)
    cm.write_csv(cm.RESULTS / "sync-error-summary.csv", rows)
    cm.write_csv(cm.RESULTS / "sync-error-replays.csv.gz", replays)
    # Does the pilot theory order the jitter levels correctly?
    order = []
    for origin in cm.ORIGINS:
        for schedule in ("shifted", "planned"):
            sel = [r for r in rows if r["origin"] == origin and r["schedule"] == schedule]
            psi = np.array([r["pilot_psi_min"] for r in sel])
            for event in ("kept_excl_up", "kept_excl_both"):
                obs = np.array([r[f"obs_{event}_rate"] for r in sel])
                pred = np.array([r[f"pred_{event}"] for r in sel])
                emp = np.array([r[f"pred_{event}_empirical"] for r in sel])
                rank = lambda x: np.argsort(np.argsort(x))
                order.append(dict(origin=origin, schedule=schedule, event=event, levels=len(sel),
                                  spearman_psi_vs_observed=float(np.corrcoef(rank(psi), rank(obs))[0, 1]),
                                  spearman_predicted_vs_observed=float(np.corrcoef(rank(pred), rank(obs))[0, 1]),
                                  mean_abs_error=float(np.mean(np.abs(pred - obs))),
                                  mean_abs_error_pilot_replay=float(np.mean(np.abs(emp - obs)))))
    cm.write_csv(cm.RESULTS / "sync-error-ordering.csv", order)
    print(f"Finished in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
