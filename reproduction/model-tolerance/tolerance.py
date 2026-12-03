"""Recompute the RPE1 angular-tolerance replay from the archived fluorescence labels."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER / "rpe1-reproduction"))
from replay import EVENTS, SCHEDULES, TEST, TOLERANCES, complex_tracks, load_labels, replay, table, write


def overlap_threshold(frames):
    """Degrees of per-family tolerance for rate lines 60 degrees per hour apart."""
    offsets = np.sort(np.mod(60 * np.asarray(frames) / 12, 180))
    gaps = np.diff(offsets, append=offsets[0] + 180)
    return (180 - gaps.max()) / 4


def main(labels, destination):
    inputs = PAPER / "source-data" / "rpe1"
    protocol = json.loads((inputs / "protocol.json").read_text())
    tracks, _ = load_labels(labels, "test")
    held = complex_tracks(tracks, protocol["held_out_track_ids"], 79)
    frozen = table(inputs / "schedule-comparison.csv")
    output = []
    for row in table(inputs / "reference-summary.csv"):
        origin, slope = int(row["start_frame"]), float(row["reference_rate_deg_h"])
        counts = replay(held, origin, slope, 100, 10000, [protocol["seed"], 1, origin, 100], TOLERANCES)
        for (name, tolerance), values in counts.items():
            if tolerance == 0:
                expected = next(r for r in frozen if int(r["start_frame"]) == origin
                                and r["data"] == "observed" and r["schedule"] == name
                                and int(r["cells_per_visit"]) == 100)
                np.testing.assert_array_equal(values, [int(expected[k]) for k in EVENTS])
            if name == "equal" and values[1:].any():
                raise ArithmeticError("Regular-schedule alias was excluded")
            output.append(dict(origin_frame=origin, schedule=name, tolerance_deg=tolerance,
                               family_overlap_threshold_deg=overlap_threshold(SCHEDULES[name]), trials=10000,
                               **dict(zip(EVENTS, values, strict=True))))
    write(destination, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=TEST)
    parser.add_argument("--output", type=Path, default=HERE/"tolerance-replay.csv")
    args = parser.parse_args()
    main(args.test, args.output)
