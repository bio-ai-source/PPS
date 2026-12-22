"""Evaluate SCN pilot-size subsampling stability while holding the evaluation pool fixed."""
from pathlib import Path
import numpy as np
import pandas as pd
import whole_domain as wd
from plane import Standardizer, dynamic_plane

cm = wd.cm
HERE = Path(__file__).resolve().parent


def main():
    table = cm.load_scn("neuron")
    keys = (table["sample"].astype(str) + ":" + table["barcode"].astype(str)).tolist()
    reservoir = cm.hashed_fraction(keys) < .2
    xx, depth = cm.log_expression(table, cm.CLOCK_MOUSE)
    times = table.ct.to_numpy()
    full = pd.read_csv(HERE / "whole_domain.csv").query("n_each==200 and regime=='common_pps' and rule=='PPS'").iloc[0]
    records = []
    for frac in (.10, .15, .20):
        for rep in range(10 if frac < .2 else 1):
            sub = cm.hashed_fraction([f"pilot-size:{rep}:" + k for k in keys]) < frac / .2 if frac < .2 else np.ones_like(reservoir)
            mask = reservoir & sub
            scaled = Standardizer(xx[mask], depth[mask])(xx, depth)
            plane, _, _ = dynamic_plane(scaled[mask], times[mask], cm.CLOCK_MOUSE, cm.CANONICAL_MOUSE)
            z = scaled @ plane
            centre, weights, angles, rate = wd.pilots(z, times, mask)
            plans, _ = wd.plan(weights)
            if frac < .15:
                ss = {"fixed_full_broad": (14, 42, 54), "fixed_full_named": (14, 18, 54)}
            else:
                ss = {"named_pps": plans["PPS"][0], "broad_pps": plans["band"][0],
                      "broad_normalized": plans["band_normalized"][0],
                      "fixed_full_broad": (14, 42, 54), "fixed_full_named": (14, 18, 54)}
            held = {i: z[(~reservoir) & (times == i)] for i in wd.TIMES}
            arcs = wd.replay_arcs(held, centre, 200, {t for sc in ss.values() for t in sc})
            outputs = {}
            for rule, sched in ss.items():
                own = wd.tolerance(angles, rate, sched)
                for regime, eta in [("own", own), ("common_pps", float(full.eta_deg))]:
                    cachekey = (sched, float(eta))
                    if cachekey not in outputs:
                        outputs[cachekey] = wd.evaluate(arcs, sched, eta)[0]
                    d = outputs[cachekey]
                    sname = "-".join(map(str, sched))
                    records.append(dict(fraction=frac, repeat=rep, rule=rule, regime=regime, schedule=sname,
                                        pilot_n=int(mask.sum()), pilot_per_visit=mask.sum() / 12,
                                        pilot_rate=rate, eta_deg=eta, kept_n=d["reference_n"],
                                        named_n=d["named_n"], loc4_n=d["localized_4_n"], loc2_n=d["localized_2_n"]))
    tab = pd.DataFrame(records)
    summaries = []
    for (frac, rule, regime), g in tab.groupby(["fraction", "rule", "regime"]):
        entry = dict(fraction=frac, rule=rule, regime=regime, pilots=len(g),
                     target_schedule_count=int((g.schedule == "14-42-54").sum()),
                     median_pilot_size_per_visit=g.pilot_per_visit.median())
        for col in ("kept_n", "named_n", "loc4_n", "loc2_n"):
            for name in ("median", "min", "max"):
                entry[name + "_" + col] = getattr(g[col], name)()
        summaries.append(entry)
    out = pd.DataFrame(summaries)
    tab.to_csv(HERE / "pilot_stability.csv", index=False, float_format="%.10g")
    out.to_csv(HERE / "pilot_stability_summary.csv", index=False, float_format="%.10g")
    print(out.query("regime=='common_pps'")[["fraction", "rule", "median_loc4_n", "min_loc4_n", "max_loc4_n"]].to_string(index=False))


if __name__ == "__main__":
    main()
