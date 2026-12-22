"""PPS planning with equal and shifted visits and a real pilot profile."""
import csv
from pathlib import Path

import numpy as np
import ppsdesign as pps


def main():
    rho = [0.6] * 3
    q = pps.angular_information([100] * 3, rho)
    print("Exact alias gaps at 0, 3, 6 h (deg/h):",
          np.round(np.rad2deg(pps.exact_aliases([0, 3, 6], q, np.pi)), 3).tolist())
    times = [0, 31 / 12, 6]
    for method, label in [
        ("np", "Closest-pair planning approximation"),
        ("reflection", "Reflection necessary bound (matched spectrum)"),
        ("cap", "Total-variation necessary bound"),
    ]:
        total, per_visit = pps.cells_needed(times, rho, np.deg2rad(60), power=0.8, alpha=0.05, method=method)
        print(f"{label}: {total} cells total, {per_visit.tolist()} per visit")
    pilot_file = Path(__file__).with_name("rpe1-pilot-anisotropy.csv")
    with pilot_file.open(encoding="utf-8", newline="") as stream:
        pilot = list(csv.DictReader(stream))
    model = pps.table_anisotropy([float(r["time"]) for r in pilot], [float(r["anisotropy"]) for r in pilot])
    candidates = pps.lattice_schedules(0, 6, 0.25, 3)
    best, = pps.search(candidates, 300, model, np.pi, large_error=np.deg2rad(30),
                       objective="large-error", top=1)
    print(f"RPE1 pilot, {len(candidates)} schedules: {best.times.tolist()} h, {best.counts.tolist()} cells")


if __name__ == "__main__":
    main()
