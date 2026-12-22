"""Step 2. Cycle coordinates of the sequenced cells, matched to live-imaged RPE1 cycles.

The sequenced cells carry the authors' FUCCI order (published position 1-300, from G1
to G2/M; the direction is confirmed by the transcriptome in plane.py). To give each
sequenced cell a coordinate on the same scale as a live-imaged cell of known age, the
order is converted to a cycle fraction in three ways:

  era       (main) steady-state age distribution of balanced growth (ergodic rate
            analysis): the quantile u of a cell's position among the pulse-labeled cells
            gives phi = -log2(1 - u/2); a live-imaged cell of age a and cycle duration T
            has coordinate a/T;
  published (sensitivity) the published relative position used directly as a/T;
  landmark  (sensitivity) two empirical landmarks aligned explicitly: the archive channel of
            the sequenced cells (RFP) crosses 30% of its rise at a landmark position, and
            each live-imaged track's Geminin crosses 30% of its range at its own G1
            duration G (rpe1-biology `geminin_onset`). Before and after this landmark the order is
            converted to time by the steady-state age distribution with the population
            growth rate; a track of age a has coordinate k a/G before its landmark and
            k + (1 - k)(a - G)/(T - G) after it, where k is the median G/T.

The script also compares the phase composition of the sequenced plates with the
composition that balanced growth with the live-imaged durations predicts.

    python -I cycle_coordinate.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.optimize import brentq

import seqcommon as sc


def landmark(cells):
    """Position where the smoothed population curve of archive RFP crosses 30% of its rise."""
    curve = cells.groupby("position").rfp_log10.median().reindex(range(1, 301))
    curve = curve.interpolate(limit_direction="both")
    smooth = curve.rolling(sc.SMOOTH_POSITIONS, center=True, min_periods=1).median().to_numpy()
    base, top = np.quantile(smooth, [0.1, 0.9])
    level = base + sc.LANDMARK_LEVEL * (top - base)
    start = int(np.argmin(smooth[:150]))                 # after the G1 trough
    crossing = start + int(np.flatnonzero(smooth[start:] >= level)[0]) + 1
    return crossing, dict(baseline=base, plateau=top, level=level)


def live_durations():
    bio = sc.bio()
    groups = bio.load_groups()
    rows = []
    for acq in bio.UNTREATED:
        for track_id, track in groups[acq].items():
            rows.append(dict(track=track_id, acquisition=acq, frames=len(track), cycle_h=bio.cycle_hours(track),
                             g1_h=bio.geminin_onset(track, threshold=sc.LANDMARK_LEVEL)))
    return pd.DataFrame(rows)


def growth_rate(cycle_h):
    """Population growth rate lambda (1/h) from the Euler-Lotka equation 2 E[exp(-lambda T)] = 1."""
    return brentq(lambda lam: 2 * np.mean(np.exp(-lam * cycle_h)) - 1, 1e-4, 5.0)


def segment_time(u, lam, start, end):
    """Age in [start, end] at quantile u of a segment under density exp(-lam a)."""
    a0, a1 = np.exp(-lam * start), np.exp(-lam * end)
    return -np.log(a0 - u * (a0 - a1)) / lam


def main():
    cells = sc.load_cells()
    reference = sc.reference_mask(cells)
    position = cells.position.to_numpy()
    mark, curve = landmark(cells)
    before = position < mark

    live = live_durations()
    live.to_csv(sc.DERIVED / "live-durations.csv.gz", index=False)
    ok = live.g1_h.notna() & (live.g1_h < live.cycle_h)
    lam = growth_rate(live.cycle_h.to_numpy())
    kappa = float(np.median(live.g1_h[ok] / live.cycle_h[ok]))
    g1_bar = float(np.median(live.g1_h[ok]))
    t_bar = float(np.median(live.cycle_h))
    predicted_g1_share = 2 * (1 - np.mean(np.exp(-lam * live.g1_h[ok])))

    era = sc.era_fraction(position, cells.cell.tolist(), reference)
    # landmark-aligned coordinate: quantiles within each segment among reference cells
    seg_u = np.empty(len(cells))
    for segment in (True, False):
        sel = before == segment
        ref = np.sort(position[sel & reference])
        lo = np.searchsorted(ref, position[sel], side="left")
        hi = np.searchsorted(ref, position[sel], side="right")
        rank = sc.tie_rank(position[sel], cells.cell[sel].tolist())
        order = pd.Series(rank).groupby(position[sel]).transform(lambda r: (r.rank() - 0.5) / len(r)).to_numpy()
        seg_u[sel] = (lo + order * (hi - lo)) / len(ref)
    g = segment_time(np.clip(seg_u, 0, 1), lam, 0.0, g1_bar) / g1_bar
    h = (segment_time(np.clip(seg_u, 0, 1), lam, g1_bar, t_bar) - g1_bar) / (t_bar - g1_bar)
    landmark_coordinate = np.where(before, kappa * g, kappa + (1 - kappa) * h)

    pd.DataFrame({"cell": cells.cell, "era_fraction": era, "published_fraction": cells.relative_position,
                  "landmark_coordinate": landmark_coordinate, "before_landmark": before.astype(int)}).to_csv(
        sc.DERIVED / "cycle-coordinates.csv.gz", index=False, float_format="%.7g")

    # Preserve the archived row identifier for downstream readers.
    rows = [dict(quantity="RFP rise landmark (published position)", value=mark),
            dict(quantity="reporter baseline (log10)", value=curve["baseline"]),
            dict(quantity="reporter plateau (log10)", value=curve["plateau"]),
            dict(quantity="live: tracks", value=len(live)),
            dict(quantity="live: tracks with a G1 landmark", value=int(ok.sum())),
            dict(quantity="live: median cycle (h)", value=t_bar),
            dict(quantity="live: median G1 (h)", value=g1_bar),
            dict(quantity="live: median G1/cycle", value=kappa),
            dict(quantity="live: growth rate (1/h)", value=lam),
            dict(quantity="live: doubling time ln2/lambda (h)", value=np.log(2) / lam),
            dict(quantity="balanced growth: predicted share before the landmark", value=predicted_g1_share),
            dict(quantity="sequenced, pulse group: share before the landmark", value=float(before[reference].mean())),
            dict(quantity="sequenced, chase group: share before the landmark", value=float(before[~reference].mean())),
            dict(quantity="era fraction at the landmark", value=float(np.interp(mark, np.sort(position), np.sort(era))))]
    for condition, part in cells.groupby("condition"):
        rows.append(dict(quantity=f"sequenced, {condition}: share before the landmark",
                         value=float((part.position < mark).mean())))
    sc.write_csv(sc.RESULTS / "cycle-coordinate-checks.csv", rows)
    for r in rows:
        print(f"{r['quantity']:58s} {r['value']:.4g}")


if __name__ == "__main__":
    main()
