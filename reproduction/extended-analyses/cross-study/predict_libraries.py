"""Predict independent harvests using three external libraries at each frozen schedule."""
import json

import numpy as np
import pandas as pd

from transfer import CALENDARS, HERE, cm, project_external

RATES = [0., 15., 30., 105.]
DRAWS = 2000


def predict(observed, train, test, rate):
    if rate == 0:
        return np.broadcast_to(observed.mean(axis=1, keepdims=True), (len(observed), len(test)))
    wave = np.exp(1j * np.deg2rad(rate) * train)
    test_wave = np.exp(1j * np.deg2rad(rate) * test)
    deviations = wave - wave.mean()
    if np.linalg.norm(deviations) < 1e-10:
        raise ValueError("An aliased training calendar cannot estimate the complex amplitude.")
    slope = (observed @ deviations.conj()) / np.vdot(deviations, deviations)
    return observed.mean(axis=1, keepdims=True) + slope[:, None] * (test_wave - wave.mean())


def main():
    model = json.loads((HERE/"source-model.json").read_text())
    weights = pd.read_csv(HERE/"source-weights.csv")
    plans = pd.concat([pd.read_csv(HERE/f) for f in ("frozen-designs.csv", "offset-wald-designs.csv")])
    detail = []
    for study, calendar in CALENDARS.items():
        df = pd.read_csv(HERE/(study+"-panel.csv.gz"))
        z = project_external(df, weights, complex(model["centre_real"], model["centre_imag"]))
        times = df.zt.to_numpy()
        ref = cm.hashed_fraction([study+":"+barcode for barcode in df.barcode]) < .2
        gate, exact = df.hepatocyte.to_numpy(bool), ~df.panel_capped.to_numpy(bool)
        populations = {"Hepatocyte-enriched": gate & exact, "All classifiable": exact}
        if study == "GSE292219":
            populations["Capped lower bounds"] = gate
            populations["Shared marker gate"] = df.shared_marker_hepatocyte.to_numpy(bool) & exact
        for population, mask in populations.items():
            for budget in (300,600):
                local = plans[(plans.study==study) & (plans.budget==budget)]
                splits = {"Eight-hour early": (calendar[::2], [budget//3]*3),
                          "Eight-hour late": (calendar[1::2], [budget//3]*3)}
                draws = {}
                for t in calendar:
                    reservoir = z[(times==t) & mask & ~ref]
                    cap = max((int(n) for ts, ns in splits.values() for v,n in zip(ts,ns) if v==t),default=0)
                    rng = np.random.default_rng([970181, int(calendar[0]), budget, int(t)])
                    samples = np.stack([rng.choice(len(reservoir),cap,replace=False) for _ in range(DRAWS)])
                    draws[t] = reservoir[samples]
                for rule, (train, counts) in splits.items():
                    valid = np.setdiff1d(calendar, train)
                    assert len(valid) == 3 and len(set(train) & set(valid)) == 0
                    obs = np.column_stack([draws[t][:,:n].mean(axis=1) for t,n in zip(train, counts)])
                    truth = np.array([z[(times==t) & mask & ref].mean() for t in valid])
                    predictions = [predict(obs, train, valid, rate) for rate in RATES]
                    np.testing.assert_allclose(predictions[1], predictions[3], atol=1e-10,rtol=1e-10)
                    err = np.abs(np.stack(predictions[:3]) - truth)**2
                    mse = err.mean(axis=1)
                    for j,t in enumerate(valid):
                        detail.append(dict(study=study,population=population,budget=budget,rule=rule,
                                          training_zt=" ".join(map(str,train)),training_counts=" ".join(map(str,counts)),
                                          withheld_zt=t,withheld_reference_cells=int(((times==t)&mask&ref).sum()),
                                          draws=DRAWS,mse_constant=mse[0,j],mse_24h=mse[1,j],mse_12h=mse[2,j],
                                          better_than_both=int(mse[1,j]<min(mse[0,j],mse[2,j]))))
    frame = pd.DataFrame(detail)
    frame.to_csv(HERE/"library-predictions.csv",index=False,float_format="%.12g")
    frame["design"] = frame.rule.replace({"Eight-hour early":"Complementary eight-hour grids","Eight-hour late":"Complementary eight-hour grids"})
    group = ["study","population","budget","design"]
    summary = frame.groupby(group,sort=False).agg(
        withheld_libraries=("withheld_zt","nunique"),smaller_error_at_24h=("better_than_both","sum"),
        mse_constant=("mse_constant","mean"),mse_24h=("mse_24h","mean"),mse_12h=("mse_12h","mean")).reset_index()
    summary["ratio_24h_to_constant"] = summary.mse_24h/summary.mse_constant
    summary["ratio_24h_to_12h"] = summary.mse_24h/summary.mse_12h
    summary.to_csv(HERE/"library-prediction-summary.csv",index=False,float_format="%.12g")
    print(summary[(summary.population=="Hepatocyte-enriched") & (summary.budget==300)].to_string(index=False))


if __name__=="__main__":
    main()

