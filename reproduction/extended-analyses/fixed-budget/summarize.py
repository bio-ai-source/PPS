"""Aggregate within biological units before summarizing units or calculating paired contrasts."""
import numpy as np
import pandas as pd

from design_menu import HERE


def workbook_order(rule):
    """The two equal-count PPS controls follow local Fisher in the source workbook."""
    if rule == "Historical, equal counts":
        return "Local Fisher, joint", 1
    if rule == "Equal-count PPS":
        return "Local Fisher", 1
    return rule, 0


def main():
    folds = pd.read_csv(HERE / "rpe-folds.csv", dtype={"acquisition": str})
    keys = ["acquisition", "split", "start_min", "budget", "shape"]
    metrics = ["retention", "joint", "localized10"]
    quarters = folds[folds.rule.isin(["Early quarter", "Late quarter"])].groupby(keys)[metrics].mean().reset_index()
    quarters["rule"] = "Random quarter"
    data = pd.concat([folds[keys + ["rule"] + metrics], quarters], ignore_index=True)
    rows = []
    for setting, part in data.groupby(keys[1:]):
        for metric in metrics:
            pivot = part.pivot(index="acquisition", columns="rule", values=metric)
            for rule in sorted(pivot, key=workbook_order):
                values = pivot[rule].to_numpy()
                diff = (pivot["Joint forecast"] - pivot[rule]).to_numpy()
                rows.append(dict(zip(keys[1:], setting), rule=rule, endpoint=metric,
                    acquisitions=len(values), median=np.median(values),
                    minimum=values.min(), maximum=values.max(), median_difference=np.median(diff),
                    minimum_difference=diff.min(), maximum_difference=diff.max(),
                    forecast_higher=int((diff > 1e-12).sum()), tied=int((abs(diff) <= 1e-12).sum()),
                    forecast_lower=int((diff < -1e-12).sum())))
    pd.DataFrame(rows).to_csv(HERE / "rpe-summary.csv", index=False, float_format="%.10g")

    liver = pd.read_csv(HERE / "liver-folds.csv")
    outcomes = ["heldout_reference", "joint_exclude_four", "joint_exclude_distant", "retain_and_exclude_exact_alias"]
    summary = liver.groupby(["readout", "rule", "budget"], as_index=False)[outcomes].mean()
    order = sorted(summary.rule.unique(), key=workbook_order)
    summary = summary.sort_values("rule", key=lambda s: s.map(order.index), kind="stable")
    summary.to_csv(HERE / "liver-summary.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
