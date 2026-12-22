"""Freeze source-only models, candidate scores and selections before opening target data."""
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from transfer import (CALENDARS, HERE, INFERENCE, RATES, best, cm, compatible, fit_source,
                      geometry_scores, interpolate, menu, outcomes, serialize)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(modes=INFERENCE, prefix=""):
    plane, origin, src_means, src_covs, eta, shape = fit_source()
    weights = pd.DataFrame(dict(gene=cm.CLOCK_MOUSE, depth_intercept=plane.beta[0],
                                depth_slope=plane.beta[1], residual_mean=plane.mu, residual_sd=plane.sd,
                                pc_real=plane.loadings.real, pc_imag=plane.loadings.imag))
    weights.to_csv(HERE / "source-weights.csv", index=False, float_format="%.17g")
    candidates, selected = [], []
    for study, times in CALENDARS.items():
        means, cov = interpolate(src_means, times), interpolate(src_covs, times)
        tangent = np.exp(1j*(np.pi/2 + np.angle(means)))
        v = np.stack((tangent.real, tangent.imag), axis=-1)
        tangential = np.einsum("...i,...ij,...j->...", v,cov,v)
        info = (4*abs(means)**2/tangential).mean(axis=0)
        for budget in (300,600):
            rng = np.random.default_rng([476218, int(times[0]), budget])
            draws = rng.integers(len(means), size=512)
            covariance = cov[draws]
            noise = np.einsum("...ij,...j->...i", np.linalg.cholesky(covariance),
                              rng.standard_normal((len(draws),6,2)))
            noise = noise[...,0] + 1j*noise[...,1]
            visits, counts = menu(list(combinations(range(6),3)), budget)
            pps, window, _ = geometry_scores(times, visits, counts, info, RATES[1:3]-15., 360.)
            equal = np.ptp(counts,axis=1)==0
            regular = np.diff(visits,axis=1)
            regular = equal & (regular[:,0]==regular[:,1])
            for mode in modes:
                score = []
                for indices, n in zip(visits, counts):
                    noisy = means[draws][:,indices] + noise[:,indices] / np.sqrt(n)
                    accepted = compatible(mode, noisy, covariance[:,indices], n, times[indices],
                                          RATES, eta, shape)
                    score.append(outcomes(accepted)[:,1].mean())
                score = np.asarray(score)
                choices = {"Forecast": best(score,tie=pps),
                           "Forecast equal counts": best(score,equal,pps),
                           "Best regular": best(score,regular,pps),
                           "Eight-hour early": best(score,equal & (visits==[0,2,4]).all(axis=1)),
                           "Eight-hour late": best(score,equal & (visits==[1,3,5]).all(axis=1)),
                           "Analytic PPS": best(pps), "Normalized window":best(window)}
                def row(i):
                    return dict(study=study,analysis=mode,budget=budget,zt=serialize(times[visits[i]]),
                                cell_counts=serialize(counts[i]),forecast=score[i],pps=pps[i],window=window[i])
                candidates.extend(row(i) for i in range(len(score)))
                selected.extend(dict(rule=rule,**row(i)) for rule,i in choices.items())
    menu_file = "offset-wald-menu.csv" if prefix else "source-menu.csv"
    design_file = "offset-wald-designs.csv" if prefix else "frozen-designs.csv"
    model_file = "offset-wald-model.json" if prefix else "source-model.json"
    pd.DataFrame(candidates).to_csv(HERE / menu_file, index=False, float_format="%.12g")
    pd.DataFrame(selected).to_csv(HERE / design_file, index=False, float_format="%.12g")
    model = dict(training="GSE145197", training_mice=10, source_combinations=len(src_means),
                 centre_real=origin.real, centre_imag=origin.imag, angular_allowance_deg=eta,
                 relative_shape_allowance=shape, simulations=512,
                 training_sha256=digest(HERE.parent/"liver/liver-clock-cells.csv.gz"),
                 protocol_sha256=digest(HERE/"PROTOCOL.md"),
                 design_sha256=digest(HERE / design_file), weights_sha256=digest(HERE/"source-weights.csv"))
    if prefix:
        model["offset_wald_sha256"] = digest(HERE/"OFFSET-WALD.md")
    (HERE / model_file).write_text(json.dumps(model,indent=2)+"\n",encoding="utf-8")
    print("Source-only plan frozen.",model,flush=True)


if __name__=="__main__":
    main()

