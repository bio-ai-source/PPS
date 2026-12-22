"""Recompute RPE1 transfer fits and verify the archived paired schedule replays."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from replay import (
    EVENTS, PAPER, TEST, TRAIN, complex_tracks, dense, load_labels, replay, table, write,
)


def run(test_path, train_path, output):
    test, test_hashes = load_labels(test_path, "test")
    train, train_hashes = load_labels(train_path, "train")
    if test.keys() & train.keys() or set(test_hashes.values()) & set(train_hashes.values()):
        raise ValueError("The test and training label archives overlap")
    groups = defaultdict(list)
    for track_id in sorted(train):
        groups[track_id.split(".")[0]].append(track_id)

    source = PAPER / "rpe1-transfer" / "results"
    fits = table(source / "dense-fits.csv")
    archived_replays = table(source / "schedule-transfer.csv")
    protocol = json.loads((PAPER / "source-data" / "rpe1" / "protocol.json").read_text())
    slopes = {int(row["start_frame"]): float(row["reference_rate_deg_h"])
              for row in table(PAPER / "source-data" / "rpe1" / "reference-summary.csv")}
    archived = {(r["filename_prefix"], int(r["start_frame"]), r["schedule"]): r
                for r in archived_replays}
    planned = {(prefix, origin) for prefix in groups for origin in slopes}
    if planned != {(r["filename_prefix"], int(r["start_frame"])) for r in fits}:
        raise ValueError("Prefix and origin combinations differ from the source table")
    t = np.arange(73) / 12
    fit_rows, replay_rows = [], []
    for row in fits:
        prefix, origin = row["filename_prefix"], int(row["start_frame"])
        ids = groups[prefix]
        if len(ids) != int(row["tracks"]):
            raise ValueError(f"Archive count mismatch at prefix {prefix}")
        z = complex_tracks(train, ids, 79)
        angle, gap = dense(z[:, origin:origin+73])
        slope, intercept = np.polyfit(t, angle, 1)
        frozen = slopes[origin]
        frozen_intercept = (angle - frozen*t).mean()
        estimates = dict(
            frozen_reference_deg_h=frozen, prefix_descriptive_slope_deg_h=slope,
            max_residual_own_slope_deg=max(abs(angle - slope*t - intercept)),
            max_residual_frozen_slope_deg=max(abs(angle - frozen*t - frozen_intercept)),
            min_relative_eigengap=min(gap),
        )
        for field, value in estimates.items():
            np.testing.assert_allclose(value, float(row[field]), rtol=0, atol=1e-8,
                                       err_msg=f"{prefix}, origin {origin}, {field}")
        fit_rows.append(dict(filename_prefix=prefix, tracks=len(ids), start_frame=origin, **estimates))
        trials = 5000
        draws = replay(z, origin, frozen, 100, trials, [protocol["seed"], 1, origin, 100])
        for (name, _), values in draws.items():
            record = archived[prefix, origin, name]
            if int(record["trials"]) != trials or int(record["cells_per_visit"]) != 100:
                raise ValueError("Stored transfer-replay budget differs from the protocol")
            if name == "equal" and np.any(values[1:]):
                raise ValueError("Equally spaced visits separated an exact alias")
            np.testing.assert_array_equal(values, [int(record[event]) for event in EVENTS],
                                          err_msg=f"{prefix}, origin {origin}, {name}")
            replay_rows.append(dict(filename_prefix=prefix, start_frame=origin, schedule=name,
                                    trials=trials, cells_per_visit=100, **dict(zip(EVENTS, values))))
    write(output / "transfer-fits.csv", fit_rows)
    write(output / "transfer-replays.csv", replay_rows)
    print(f"Verified {len(fit_rows)} prefix/origin fits from {len(train)} tracks.")
    print(f"Reproduced all four decision counts in {len(replay_rows)} archived schedule rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=TEST)
    parser.add_argument("--train", type=Path, default=TRAIN)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.test, args.train, args.output)
