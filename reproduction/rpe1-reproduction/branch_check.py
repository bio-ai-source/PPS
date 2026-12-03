"""Verify all components and widths of the three-visit RPE1 rate sets."""
import argparse
import json
from pathlib import Path

import numpy as np

from rate_intervals import interval_summary
from replay import PAPER, TEST, SCHEDULES, complex_tracks, dense, load_labels, moment_arcs, table, write


def verify(z, origin, reference_fit, n, archived, seed):
    """Replay two schedules and both observed and aligned axis paths using matched draws."""
    fields = ("components", "width", "hull", "weak", "middle_error", "middle_radius")
    rows = {(name, tag): {key: [] for key in fields} for name in SCHEDULES for tag in ("observed","aligned")}
    held_deg, _ = dense(z[:, origin:origin+73])
    held_angle = np.deg2rad(held_deg)
    correction = np.deg2rad(reference_fit - held_deg)
    rng = np.random.default_rng([seed, 1, origin, n])
    for start in range(0, 10000, 256):
        ids = rng.integers(len(z), size=(min(256,10000-start), 3, n))
        arcs, sample_axes = {}, {}
        for name, frames in SCHEDULES.items():
            for slot, frame in enumerate(frames):
                if frame not in arcs:
                    values = z[ids[:,slot],origin+frame]
                    arcs[frame] = moment_arcs(values, .05/3)
                    sample_axes[frame] = np.angle(((values-values.mean(axis=1,keepdims=True))**2).mean(axis=1))/2
            centers,radii = (np.column_stack(col) for col in zip(*(arcs[frame] for frame in frames)))
            middle = frames[1]
            error = (sample_axes[middle] - held_angle[middle] + np.pi/2) % np.pi - np.pi/2
            times = np.asarray(frames)/12
            for tag in ("observed","aligned"):
                centers_tag = centers if tag == "observed" else centers + correction[list(frames)]
                components, width, hull = interval_summary(centers_tag,radii,times)
                values = (components,width,hull,(radii >= np.pi/2-1e-12).any(axis=1),
                          np.rad2deg(abs(error)), np.rad2deg(radii[:,1]))
                for key,v in zip(fields,values,strict=True):
                    rows[name,tag][key].append(v)
    outputs=[]
    for (name,tag),parts in rows.items():
        c,width,hull,weak,err,radii = (np.concatenate(v) for v in parts.values())
        nonempty=c>0
        q25, med, q75=np.quantile(width[nonempty],[.25,.5,.75])
        stats=dict(empty_sets=int(sum(~nonempty)), disconnected_sets=int(sum(c>1)),median_set_width_deg_h=med,
                   width_q25_deg_h=q25,width_q75_deg_h=q75,median_hull_width_deg_h=np.median(hull[nonempty]),
                   weak_visit_trials=int(sum(weak)),middle_abs_axis_error_p95_deg=np.quantile(err,.95),
                   middle_median_arc_half_width_deg=np.median(radii))
        original=next(r for r in archived if int(r["start_frame"])==origin and int(r["cells_per_visit"])==n
                      and r["schedule"]==name and r["data"]==tag)
        for key,v in stats.items():
            np.testing.assert_allclose(v,float(original[key]),atol=1e-8,rtol=1e-10,
                                       err_msg=f"{key}, origin {origin}, {n} draws, {name}, {tag}")
        outputs.append(dict(start_frame=origin,cells_per_visit=n,schedule=name,data=tag,**stats))
    return outputs


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=TEST)
    parser.add_argument("--output", type=Path, default=Path("check/rpe1-raw/branch-check.csv"))
    args=parser.parse_args()
    source=PAPER / "source-data" / "rpe1"
    protocol=json.loads((source / "protocol.json").read_text())
    test,_=load_labels(args.test,"test")
    reference,held=(complex_tracks(test, protocol[k+"_track_ids"],79) for k in ("reference","held_out"))
    archived=table(source/"schedule-comparison.csv")
    output=[]
    times=np.arange(73)/12
    for origin in (0,6):
        angles,_=dense(reference[:,origin:origin+73])
        fit=np.polyval(np.polyfit(times,angles,1),times)
        for n in (50,100):
            output.extend(verify(held,origin,fit,n,archived,protocol["seed"]))
    write(args.output,output)
    print("Verified 16 RPE1 rate-set comparisons, including empty and disconnected sets and their widths.")
