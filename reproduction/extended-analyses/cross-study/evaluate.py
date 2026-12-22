"""Open the two external study tables only after reading and verifying the frozen plans."""
from functools import lru_cache
from itertools import permutations
import json

import numpy as np
import pandas as pd

from plan import digest
from transfer import (CALENDARS, HERE, OUTCOMES, RATES, cm, compatible, outcomes,
                      profile_distance, project_external, unbiased_visit_covariance)
from designs import statistic

R = 2000


def reference_check(z, t, mask, calendar):
    centroids = np.array([z[mask & (t==time)].mean() for time in calendar])
    rates = np.arange(-150,751)/20
    loss, length, _ = profile_distance(centroids, calendar, rates)
    target = int(np.flatnonzero(rates==15)[0])
    ordered = np.array([centroids[list(idx)] for idx in permutations(range(6))])
    null, _, _ = profile_distance(ordered, calendar, np.array([15.]))
    wins = int((null[:,0]<=loss[target]+1e-9).sum())
    return dict(best_rate=rates[np.argmin(loss)], reference_shape_residual=loss[target]/length,
                good_permutations=wins, permutations=len(ordered), permutation_p=wins/len(ordered))


def main():
    model_specs = (("source-model.json", "frozen-designs.csv"), ("offset-wald-model.json", "offset-wald-designs.csv"))
    models = [json.loads((HERE/mf).read_text()) for mf, _ in model_specs]
    for (_, df), model in zip(model_specs, models):
        assert model["protocol_sha256"]==digest(HERE/"PROTOCOL.md")
        assert model["design_sha256"]==digest(HERE/df)
        assert model["weights_sha256"]==digest(HERE/"source-weights.csv")
    assert models[1]["offset_wald_sha256"] == digest(HERE/"OFFSET-WALD.md")
    weights = pd.read_csv(HERE/"source-weights.csv")
    assert weights.gene.tolist()==cm.CLOCK_MOUSE
    model = models[0]
    plans = pd.concat([pd.read_csv(HERE/df) for _, df in model_specs])
    rows, pairs, references, breakdown = [], [], [], []
    for study,times in CALENDARS.items():
        table = pd.read_csv(HERE/(study+"-panel.csv.gz"))
        assert table.barcode.is_unique and set(table.zt)==set(times)
        data = project_external(table, weights, complex(model["centre_real"],model["centre_imag"]))
        t = table.zt.to_numpy()
        ref = cm.hashed_fraction([study+":"+s for s in table.barcode]) < .2
        exact=~table.panel_capped.to_numpy(bool)
        gate=table.hepatocyte.to_numpy(bool)
        populations=[("Hepatocyte-enriched",gate & exact),("All classifiable",exact)]
        if study=="GSE292219":
            populations.extend([("Capped lower bounds",gate),
                                ("Shared marker gate",table.shared_marker_hepatocyte.to_numpy(bool) & exact)])
        for pop,mask in populations:
            for time in times:
                breakdown.append(dict(study=study,population=pop,zt=time,reference_cells=int((mask & ref & (t==time)).sum()),
                                      evaluation_cells=int((mask & ~ref & (t==time)).sum())))
            references.append(dict(study=study,population=pop,reference_cells=(mask & ref).sum(),
                                   **reference_check(data,t,mask & ref,times)))
            pools = {time:data[mask & ~ref & (t==time)] for time in times}
            for budget in (300,600):
                group = plans[(plans.study==study) & (plans.budget==budget)]
                rng = np.random.default_rng([552091, int(times[0]), budget])
                samples = {}
                for time in times:
                    alln = [n for v,c in zip(group.zt,group.cell_counts)
                            for s,n in zip(map(int,v.split()),map(int,c.split())) if s==time]
                    maxn = max(alln,default=0)
                    if maxn>len(pools[time]):
                        raise ValueError(f"{study}, {pop}, {time}: {maxn} requested, {len(pools[time])} available")
                    samples[time] = np.stack([rng.choice(len(pools[time]),maxn,replace=False) for _ in range(R)])
                @lru_cache(maxsize=None)
                def moment(time,n):
                    return statistic("mean",pools[time][samples[time][:,:n]],0.)
                for mode, designs in group.groupby("analysis",sort=False):
                    by_rule = {}
                    for p in designs.itertuples():
                        v = np.array([int(a) for a in p.zt.split()])
                        counts = np.array([int(a) for a in p.cell_counts.split()])
                        assert counts.sum()==budget and len(set(v))==3
                        moments,covs = zip(*(moment(time,n) for time,n in zip(v,counts)))
                        cov = np.stack(covs,axis=1)
                        if mode == "Profiled origin, Wald":
                            cov = unbiased_visit_covariance(cov, counts)
                        accept = compatible(mode,np.stack(moments,axis=1),cov,counts,
                                            v,RATES,model["angular_allowance_deg"],model["relative_shape_allowance"])
                        hit = outcomes(accept)
                        by_rule[p.rule] = hit.astype(float)
                        rows.append(dict(study=study,population=pop,budget=budget,analysis=mode,rule=p.rule,
                                         zt=p.zt,cell_counts=p.cell_counts,replays=R,**dict(zip(OUTCOMES,hit.mean(axis=0)))))
                    fixed = (by_rule["Eight-hour early"]+by_rule["Eight-hour late"])/2
                    by_rule["Fixed eight-hour average"] = fixed
                    rows.append(dict(study=study,population=pop,budget=budget,analysis=mode,rule="Fixed eight-hour average",
                                     zt="Both eight-hour triples",cell_counts="Equal",replays=R,**dict(zip(OUTCOMES,fixed.mean(axis=0)))))
                    for comparator, indicators in by_rule.items():
                        delta = (by_rule["Forecast"]-indicators)[:,1]
                        pairs.append(dict(study=study,population=pop,budget=budget,analysis=mode,comparator=comparator,
                                          paired_draws=R,gain=delta.mean(),conditional_mcse=delta.std(ddof=1)/np.sqrt(R),
                                          draws_higher=(delta>0).sum(),draws_lower=(delta<0).sum(),draws_tied=(delta==0).sum()))
    for name,records in (("study-results",rows),("study-pairs",pairs),("reference-coherence",references),("holdout-counts",breakdown)):
        pd.DataFrame(records).to_csv(HERE/(name+".csv"),index=False,float_format="%.12g")
    print(pd.DataFrame(rows).query("population=='Hepatocyte-enriched' and budget==300 and rule in ['Forecast','Best regular','Fixed eight-hour average']").to_string(index=False),flush=True)


if __name__=="__main__":
    main()

