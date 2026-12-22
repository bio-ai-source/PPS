"""Select a design to confine the entire untreated RPE1 rate set, holding out each acquisition."""
import numpy as np
import pandas as pd

from rpe_budget import (HERE, MIDDLE, TRIPLES, best, cm, evaluate, forecast_joint_success,
                        geometry_scores, menu, serialize, training_data, train_indices)


def main():
    origin, budget = 6, 150
    visits, counts = menu(TRIPLES, budget)
    equal = np.ptp(counts, axis=1)==0
    quarters = np.isin(visits[:,1], (18,54))
    pilots, forecasts, residuals = training_data(origin, budget)
    rows = []
    for fold, group in enumerate(cm.ACQUISITIONS):
        training = train_indices(fold, "acquisition")
        info = 4 * np.mean([forecasts[j].information for j in training], axis=0)
        farthest = max(max(abs(b-pilots[j].slope) for b in cm.DOMAIN) for j in training)
        gaps = np.linspace(10., farthest, int(np.ceil((farthest-10.)/.1))+1)
        pps, window, fisher = [np.empty(len(visits)) for _ in range(3)]
        for start in range(0, len(visits), 64):
            sl = slice(start, start+64)
            pps[sl], window[sl], fisher[sl] = geometry_scores(cm.TIMES, visits[sl], counts[sl], info, gaps, 180.)
        for shape in (False, True):
            correction = np.mean(residuals[training], axis=0) if shape else np.zeros(73)
            tolerance = {m:max(cm.required_tolerance(pilots[j].angle-correction, (0,m,72),
                               pilots[j].slope) for j in training) for m in MIDDLE}
            tol = [tolerance[m] for m in visits[:,1]]
            power = np.zeros(len(visits))
            for j in training:
                slope = pilots[j].slope
                power += forecast_joint_success(forecasts[j], cm.TIMES, visits, counts, slope,
                            slope+np.array([-60.,60.]),180., tol, correction,
                            domain=cm.DOMAIN, confinement=(slope-10,slope+10)) / len(training)
            indices = {"Whole-set forecast":best(power, tie=pps), "Forecast, quarters":best(power, quarters, pps),
                       "Forecast, equal counts":best(power, equal, pps),
                       "Whole-set analytic PPS":best(pps), "Whole-set weighted window":best(window),
                       "Local Fisher":best(fisher), "Fixed early":best(pps, equal & (visits[:,1]==18)),
                       "Fixed late":best(pps, equal & (visits[:,1]==54))}
            plans = {name:(int(visits[i,1]),tuple(counts[i]), power[i]) for name,i in indices.items()}
            events, _ = evaluate(group, origin, budget, plans, tolerance, correction)
            for name, (m, allocation, prediction) in plans.items():
                keep, joint, loc = events[name].mean(axis=0)
                rows.append(dict(acquisition=group, training=" ".join(cm.ACQUISITIONS[j] for j in training),
                            shape=int(shape), rule=name, middle_frame=m, cell_counts=serialize(allocation),
                            budget=budget, forecast=prediction, replays=len(events[name]), tolerance_deg=tolerance[m],
                            retention=keep, joint=joint, localized10=loc))
    pd.DataFrame(rows).to_csv(HERE/"rpe-localization.csv", index=False, float_format="%.10g")
    print("RPE1: complete rate-set designs evaluated in nine held-out acquisitions.")


if __name__=="__main__":
    main()
