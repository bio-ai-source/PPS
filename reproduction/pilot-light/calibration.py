"""Leave-one-acquisition-out empirical prediction intervals and decision accuracy of pilot plans.

    python pilot-light/calibration.py

Input: rpe1-destructive/results/prospective-predictions.csv (Supplementary Note 5), which holds,
for every acquisition, window origin, budget and schedule, the 20%-pilot predictions (plug-in
Gaussian, pilot-bootstrap mean with its 5-95% interval, and pilot replay) and the observed
destructive frequencies.

1. Coverage of the published 5-95% pilot-bootstrap intervals (sampling uncertainty only).
2. Leave-one-acquisition-out residual intervals: all schedule-origin residuals from every
   other acquisition at the same budget define the empirical quantile. The hold-out unit is
   an acquisition and the score unit is a schedule-origin condition. The quantile is either
   absolute or scaled by the pilot-bootstrap half-width plus 0.02. Reported coverage is
   empirical across held-out conditions. Historical filenames and column names retain the
   term "conformal" for compatibility.
3. Decisions: within each acquisition, origin and budget, the rank agreement of predicted and
   observed success across the five schedules, whether the predicted best schedule is within
   10 percentage points of the observed best, and the accuracy of go/no-go calls at 50%.

Outputs: pilot-light/results/conformal-intervals.csv, decision-accuracy.csv.
"""
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER / "rpe1-destructive"))
import common as cm  # noqa: E402

RESULTS = HERE / "results"
EVENTS = ("kept", "kept_excl_up", "kept_excl_lo", "kept_excl_both")
PREDICTORS = {"plug-in": "", "pilot-bootstrap mean": "_boot_mean", "pilot replay": "_empirical"}
LEVEL = 0.90


def spearman(x, y):
    rx = rankdata(x, method="average")
    ry = rankdata(y, method="average")
    if np.ptp(rx) == 0 or np.ptp(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def conformal_quantile(scores, level=LEVEL):
    scores = np.sort(np.asarray(scores))
    m = len(scores)
    k = math.ceil(level * (m + 1))
    return float(scores[min(k, m) - 1]) if k <= m else float("inf")


def main():
    rows = cm.read_csv(PAPER / "rpe1-destructive" / "results" / "prospective-predictions.csv")
    for r in rows:
        r["acquisition"] = r["acquisition"].zfill(4)
    subsets = {"n=50, schedules other than equal": lambda r: r["n"] == "50" and r["schedule"] != "equal",
               "n=50, all schedules": lambda r: r["n"] == "50",
               "n=100, all schedules": lambda r: r["n"] == "100"}
    out = []
    for subset, keep in subsets.items():
        chosen = [r for r in rows if keep(r)]
        acq = np.array([r["acquisition"] for r in chosen])
        for event in EVENTS:
            obs = np.array([float(r[f"obs_{event}_rate"]) for r in chosen])
            lo = np.array([float(r[f"pred_{event}_p05"]) for r in chosen])
            hi = np.array([float(r[f"pred_{event}_p95"]) for r in chosen])
            half = (hi - lo) / 2
            for predictor, suffix in PREDICTORS.items():
                pred = np.array([float(r[f"pred_{event}{suffix}"]) for r in chosen])
                resid = np.abs(obs - pred)
                record = dict(subset=subset, event=event, predictor=predictor, points=len(chosen),
                              acquisitions=len(set(acq)), mean_abs_error=float(resid.mean()),
                              bootstrap_interval_coverage=float(np.mean((obs >= lo - 1e-9) & (obs <= hi + 1e-9))),
                              bootstrap_interval_mean_width=float(np.mean(hi - lo)))
                for kind in ("absolute", "normalized"):
                    covered, widths = [], []
                    for a in sorted(set(acq)):
                        train, test = acq != a, acq == a
                        if kind == "absolute":
                            qhat = conformal_quantile(resid[train])
                            width = np.full(test.sum(), qhat)
                        else:
                            scale = half + 0.02
                            qhat = conformal_quantile(resid[train] / scale[train])
                            width = qhat * scale[test]
                        lower = np.clip(pred[test] - width, 0, 1)
                        upper = np.clip(pred[test] + width, 0, 1)
                        covered += list((obs[test] >= lower - 1e-9) & (obs[test] <= upper + 1e-9))
                        widths += list(upper - lower)
                    record[f"conformal_{kind}_coverage"] = float(np.mean(covered))
                    record[f"conformal_{kind}_mean_width"] = float(np.mean(widths))
                out.append(record)
    cm.write_csv(RESULTS / "conformal-intervals.csv", out)

    # decision-level accuracy across the five schedules of each experiment
    decisions = []
    keys = sorted({(r["acquisition"], r["origin"], r["n"]) for r in rows})
    for event in ("kept_excl_both", "kept_excl_up"):
        for predictor, suffix in PREDICTORS.items():
            rho, best_ok, go_ok, go_total, top_match = [], 0, 0, 0, 0
            for key in keys:
                group = [r for r in rows if (r["acquisition"], r["origin"], r["n"]) == key]
                pred = np.array([float(r[f"pred_{event}{suffix}"]) for r in group])
                obs = np.array([float(r[f"obs_{event}_rate"]) for r in group])
                rho.append(spearman(pred, obs))
                best_ok += obs[np.argmax(pred)] >= obs.max() - 0.10
                top_match += np.argmax(pred) == np.argmax(obs)
                go_ok += int(np.sum((pred >= 0.5) == (obs >= 0.5)))
                go_total += len(group)
            decisions.append(dict(event=event, predictor=predictor, experiments=len(keys),
                                  median_spearman=float(np.nanmedian(rho)),
                                  share_spearman_positive=float(np.nanmean(np.array(rho) > 0)),
                                  predicted_best_within_10_points=best_ok / len(keys),
                                  predicted_best_is_observed_best=top_match / len(keys),
                                  go_no_go_accuracy_at_50=go_ok / go_total, schedule_calls=go_total))
    cm.write_csv(RESULTS / "decision-accuracy.csv", decisions)
    for d in decisions:
        print(d)
    for r in out:
        if r["event"] == "kept_excl_both" or r["subset"].startswith("n=100"):
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
