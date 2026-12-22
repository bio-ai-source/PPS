"""Directed (360-degree) circadian planning with PPS and the mouse SCN pilot weights."""
import csv
from pathlib import Path

import numpy as np
import ppsdesign as pps


def main():
    # 1. Exact aliases on a 24-h directed sampling grid over [-7.5, 37.5] deg/h (width 45 deg/h)
    w_uniform = pps.directed_information([100, 100, 100], [0.5, 0.5, 0.5])
    aliases = pps.exact_aliases([0, 24, 48], w_uniform, np.deg2rad(45), readout="directed")
    print("Exact directed alias gaps at 0, 24, 48 h (deg/h):",
          np.round(np.rad2deg(aliases), 3).tolist())

    # 2. Optimize a 3-harvest circadian schedule across all 220 triples on CT14..58
    pilot_file = Path(__file__).with_name("scn-pilot-weights.csv")
    with pilot_file.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    model = pps.table_weights([float(r["time"]) for r in rows], [float(r["weight"]) for r in rows])
    candidates = pps.lattice_schedules(14, 58, 4, 3, fixed=())
    band = (np.deg2rad(2.0), np.deg2rad(22.6))
    best, = pps.search(
        candidates, 600, model, np.deg2rad(45.0), objective="maximin", band=band,
        readout="directed", per_cell_weights=True, top=1,
    )
    summary = pps.evaluate(
        best.times, best.counts, model, np.deg2rad(45.0), band=band,
        readout="directed", per_cell_weights=True,
    )
    print(f"Mouse SCN band-targeted optimum ({len(candidates)} triples): "
          f"CT {best.times.tolist()}, counts {best.counts.tolist()}, "
          f"min band KL = {summary['min_band_kl']:.2f} nats")

    # 3. Compare required cells per visit to exclude a 15 deg/h rival (24-h vs constant)
    for label, times in [("Band PPS (CT14, 42, 54)", [14, 42, 54]),
                         ("Regular 20-h (CT14, 34, 54)", [14, 34, 54])]:
        unit_w = model(times)
        total, counts = pps.cells_needed(
            times, None, np.deg2rad(15.0), power=0.8, alpha=0.05,
            per_cell_weights=unit_w, readout="directed",
        )
        print(f"{label} vs 15 deg/h gap: {total} cells total ({counts.tolist()} per visit)")


if __name__ == "__main__":
    main()
