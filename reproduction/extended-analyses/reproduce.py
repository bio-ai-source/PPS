"""Run whole-domain and transfer analyses from bundled inputs or check the packaged numerical results."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SCRIPTS = {
    "scn": ("scn/whole_domain.py",),
    "liver": ("liver/evaluate_liver.py",),
    "readout": ("readout/assess.py",),
    "cross-study": tuple("cross-study/"+s for s in (
        "plan.py", "plan_offset_wald.py", "calibrate.py", "evaluate.py", "predict_libraries.py",
        "plot_transfer.py")),
    "fixed-budget": tuple("fixed-budget/"+s for s in (
        "rpe_budget.py", "scn_budget.py", "liver_budget.py", "summarize.py", "plot_budget.py")),
}


def table(name):
    return pd.read_csv(ROOT / name)


def select(df, **keys):
    for column, value in keys.items():
        df = df[df[column] == value]
    if df.empty:
        raise ValueError(f"No matching rows for {keys}")
    return df


def one(df, **keys):
    rows = select(df, **keys)
    if len(rows) != 1:
        raise ValueError(f"Expected one row for {keys}, found {len(rows)}")
    return rows.iloc[0]


def close(actual, expected, tol=1e-6):
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=0)


def check_scn():
    df = select(table("scn/whole_domain.csv"), n_each=200, regime="common_pps")
    pps = one(df, rule="PPS")
    band = one(df, rule="band")
    close([pps.replays, pps.reference_n, pps.named_n, pps.joint_named_accepts_24,
           pps.localized_4_n], [1000, 998, 888, 876, 0])
    close([band.reference_n, band.named_n, band.localized_4_n, band.localized_2_n],
          [998, 532, 869, 11])


def check_liver():
    cells = table("liver/liver-clock-cells.csv.gz")
    manifest = table("liver/liver-manifest.csv")
    close([len(cells), cells.mouse.nunique(), manifest.cells.sum(), len(cells.columns)-4],
          [18378, 10, 18378, 18])
    tests = table("liver/liver-animal-tests.csv.gz")
    close([len(tests), tests.fold.nunique()], [3888, 36])
    pairs = tests[["training_mice", "test_mice"]].drop_duplicates()
    for training, held_out in pairs.itertuples(index=False, name=None):
        if set(training.split()) & set(held_out.split()):
            raise ValueError(f"Mouse appears in both sets: {training} / {held_out}")
    df = table("liver/liver-summary.csv")
    close(df.retain_and_exclude_exact_alias, 0)
    pilot = select(df, tolerance="pilot_four_time")
    for rule, expected in (("PPS", [.893843, .990069, .000556]),
                           ("Local Fisher", [.893843, .990069, .000556]),
                           ("Equal spacing", [.673657, .941181, .005451])):
        n100, n200 = (one(pilot, rule=rule, n_cells=n) for n in (100, 200))
        close([n100.joint_exclude_distant, n200.joint_exclude_distant, n200.joint_exclude_four],
              expected)


def check_readout():
    df = select(table("readout/plate-phase.csv"), scheme="plate ID")
    close(df.groupby("readout").held_out.nunique().sort_index(), [12, 12])
    close(df.groupby("readout").held_out_cells.sum().sort_index(), [5422, 5422])
    close(df.groupby("readout").two_channel_predictive_R2.median().sort_index(),
          [.620145, .586585])


def check_fixed_budget():
    def data(name):
        return table("fixed-budget/"+name)
    folds = pd.read_csv(ROOT/"fixed-budget/rpe-folds.csv", dtype={"acquisition":str})
    for row in folds.itertuples(index=False):
        assert row.acquisition not in row.training.split()
        assert sum(map(int, row.cell_counts.split())) == row.budget
        assert row.localized10 <= row.retention and row.joint <= row.retention
    primary = select(folds, split="acquisition", start_min=30, shape=0, budget=150)
    for rule, expected in (("Joint forecast",.9812), ("Historical, equal counts",.813),
                           ("Late quarter, middle-heavy",.967), ("Forecast, restricted times",.9822)):
        subset = select(primary, rule=rule)
        assert len(subset)==9
        close(subset.joint.median(), expected)
    summary = one(data("rpe-summary.csv"), split="acquisition", start_min=30, shape=0, budget=150,
                  rule="Random quarter", endpoint="joint")
    close([summary["median"],summary.median_difference,summary.forecast_higher], [.8755,.1245,7])
    scn = data("scn-designs.csv")
    for rule,budget,named,combined in (("Joint forecast",300,.390,0.),("Joint forecast",600,.837,0.),
            ("Broad-band PPS, equal counts",600,.532,.510),("Combined forecast",600,.670,.669),
            ("Combined forecast, equal counts",600,.841,.826)):
        row=one(scn, rule=rule,budget=budget)
        close([row.named,row.named_and_localized_4],[named,combined])
    liver = data("liver-animals.csv.gz")
    for train,test in liver[["training_mice","test_mice"]].drop_duplicates().itertuples(index=False):
        assert not set(train.split()).intersection(test.split())
    assert liver.retain_and_exclude_exact_alias.eq(0.).all()
    assert set(liver.readout) == {"Clock plane"}
    close(one(data("liver-summary.csv"),readout="Clock plane",rule="Distant forecast",budget=300).joint_exclude_distant,
          .9480555556, tol=5e-5)


def check_cross_study():
    def data(name):
        return table("cross-study/" + name + ".csv")

    designs = data("study-results")
    assert len(designs) == 192 and set(designs.study) == {"GSE288579", "GSE292219"}
    assert set(designs.analysis) == {"Frozen origin", "Profiled origin, Wald"}
    manifest = data("raw-manifest")
    assert manifest.groupby("study").size().to_dict() == {"GSE288579": 1, "GSE292219": 6}
    assert manifest.file_sha256.str.fullmatch("[0-9a-f]{64}").all()
    assert set(designs.budget) == {300, 600} and designs.replays.eq(2000).all()
    assert designs.spurious_alias_exclusion.eq(0).all()
    assert ((designs.joint_four <= designs.joint_distant) & (designs.joint_distant <= designs.retain)).all()
    pairs = data("study-pairs")
    assert (pairs.draws_higher + pairs.draws_lower + pairs.draws_tied).eq(2000).all()
    close(one(designs, study="GSE288579", population="Hepatocyte-enriched", budget=300,
              analysis="Frozen origin", rule="Forecast").joint_distant, .9905)
    close(one(designs, study="GSE292219", population="Hepatocyte-enriched", budget=300,
              analysis="Frozen origin", rule="Fixed eight-hour average").joint_distant, .928)
    pooled = select(designs, population="Hepatocyte-enriched", budget=300,
                    analysis="Profiled origin, Wald", rule="Fixed eight-hour average")
    close(pooled.joint_distant, 1.)
    close(pooled.joint_four, 0.)
    control = data("boundary-check")
    assert len(control) == 16 and control.draws.eq(10000).all()
    counts = data("holdout-counts")
    assert len(counts) == 36 and (counts[["reference_cells", "evaluation_cells"]] > 0).all().all()
    primary = select(counts, population="Hepatocyte-enriched").groupby("study")
    for study, group in primary:
        close(group.reference_cells.sum() + group.evaluation_cells.sum(),
              select(manifest, study=study).marker_eligible_uncapped.sum())
    refs = data("reference-coherence")
    held = data("library-predictions")
    for row in held.itertuples():
        assert row.withheld_zt not in set(map(int, row.training_zt.split()))
        assert sum(map(int, row.training_counts.split())) == row.budget
    six = select(data("library-prediction-summary"), design="Complementary eight-hour grids")
    assert len(six) == 12 and six.withheld_libraries.eq(6).all()
    close(select(six, population="Hepatocyte-enriched", budget=300).sort_values("study").smaller_error_at_24h,[6,5])
    for row in refs.itertuples():
        subset = select(counts, study=row.study, population=row.population)
        assert len(subset) == 6 and row.reference_cells == subset.reference_cells.sum() and row.permutations == 720


CHECKS = {
    "scn": check_scn, "liver": check_liver,
    "readout": check_readout, "fixed-budget":check_fixed_budget, "cross-study":check_cross_study,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["check", "all", *SCRIPTS], nargs="?", default="check",
                        help="check reads tables; all or a module name regenerates then checks")
    args = parser.parse_args()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               MPLBACKEND="Agg")
    modules = SCRIPTS if args.task in {"check", "all"} else [args.task]
    for module in modules:
        if args.task != "check":
            for script in SCRIPTS[module]:
                print(f"Running {script}", flush=True)
                subprocess.run([sys.executable, "-B", str(ROOT / script)], cwd=ROOT.parent,
                               env=env, check=True)
        CHECKS[module]()
        print(f"PASS {module}", flush=True)


if __name__ == "__main__":
    main()
