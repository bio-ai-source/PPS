"""Recompute manuscript endpoints from the archived sample and fold tables."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
EXT = "extended-analyses/"

def read(path, **kwargs):
    return pd.read_csv(ROOT / path, **kwargs)

def close(x, y, atol=1e-7):
    np.testing.assert_allclose(np.asarray(x, float), y, rtol=0, atol=atol)

def check_survey():
    folder = "design-survey/results/"
    ledger, a, s = [read(folder + x + ".csv") for x in ("arm-screen", "arms", "arm-samples")]
    assert len(ledger) == ledger.accession.nunique() == 311
    assert len(s) == s["sample"].nunique() == 373
    assert set(a.accession) == set(s.accession)
    assert a.accession.nunique() == len(a) == 35
    assert a.schedule_class.value_counts().to_dict() == dict(equal=15,lattice=4,geometric=3,irregular=13)
    # Verify the experimental conditions that determine the selected timestamp lists.
    assert not s.sample_title.str.contains(r"spatialRNA|Visium|xGen|NO CHIR",case=False).any()
    expected = {
        "GSE189636": ("infection state=Mock-infected", 3, [4,7,10]),
        "GSE121600": ("medium=begm", 11, [2,4,7,12,14,17,22,31,62]),
        "GSE188936": ("protocol=standard", 10, [0,3,6,8,10,13,18,24,30,36]),
        "GSE249630": ("batch.set.id=Ctrl_6", 29, [1,2,3,4,5,6]),
    }
    for accession, (condition, count, days) in expected.items():
        arm = s[s.accession == accession]
        assert len(arm) == count and arm.stratum.str.contains(condition,regex=False).all()
        close(np.unique(arm.time_h), np.asarray(days)*24)
    assert s.loc[s.accession=="GSE121600","sample_title"].str.contains("_BEGM_").all()
    summary = read(folder + "arm-summary.csv").set_index("measure")
    assert summary.loc["equal or repeated step","count"] == 19
    close(summary.loc["equal or repeated step","fraction"],19/35)
    for r in a.itertuples():
        group = s[s.accession == r.accession]
        assert len(group) == r.n_samples and group.stratum.nunique() == 1
        times = np.unique(group.time_h)
        close(times, list(map(float, r.times_h.split(";"))), 1e-5)
        assert len(times) == r.n_times >= 3
        minute = np.rint(times*60).astype(int)
        step = np.gcd.reduce(np.diff(minute))
        close(r.first_alias_deg_per_h, float(f"{10800/step:.6g}"))

def check_design():
    d = read(EXT+"fixed-budget/rpe-folds.csv")
    f = d.query("split=='acquisition' and budget==150 and start_min==30 and shape==0")
    for name, values in {
        "Joint forecast":[.9812,.999,.0264],
        "Forecast, first tie":[.9812,.999,.0264],
        "Forecast, restricted times":[.9822,.999,.0264],
        "Late quarter, middle-heavy":[.967,.9988,.0304],
        "Analytic PPS, joint":[.8904,.999,.004],
        "Weighted window, joint":[.9476,.999,.023],
        "Equal spacing":[0,.9988,0],
    }.items():
        rows = f[f.rule == name]
        assert len(rows) == rows.acquisition.nunique() == 9
        close(rows[["joint","retention","localized10"]].median(), values)
    z = f.pivot(index="acquisition",columns="rule",values="joint")
    close([(z["Joint forecast"] - z[k]).median() for k in
           ("Weighted window, joint","Late quarter, middle-heavy")], [.0012,.0104])
    d = read("rpe1-destructive/results/prospective-predictions.csv").query("n==50")
    for df, n, rho in [(d,90,.9),(d[d.schedule!="equal"],72,.8)]:
        correlations = [spearmanr(x.pred_kept_excl_both,x.obs_kept_excl_both_rate)[0]
                        for _,x in df.groupby(["acquisition","origin"])]
        assert len(df)==n and len(correlations)==18
        close(np.median(correlations),rho,.005)

def check_drug():
    d = read(EXT+"drug/common-window-references.csv",dtype={"control":str})
    r = d[(d.treated=="pooled")&(d.control=="0303")].iloc[0]
    close([r.difference,r.ci_low,r.ci_high],[9.95,4.999175,16.607675])

def check_sequencing():
    d = read("seq-circadian/results/design-replays.csv.gz")
    d = d.query("K>=3 and signal=='mean' and tolerance=='declared'")
    pred = d["predicted excl far"]
    err = abs(pred-d["observed excl far"])
    middle = pred.between(.2,.8)
    assert len(d)==3575 and (pred==0).sum()==1671 and middle.sum()==409
    close([err.mean(),err[middle].mean()],[.042,.1987],.0001)
    high = d[d["predicted excl all"]>.8]
    assert len(high)==146
    close(high[["predicted excl all","observed excl all"]].mean(),[.9469,.7326],.0001)
    z = d.query("K==3 and span==40 and min_gap==20").groupby("n")["observed excl all"]
    close(z.mean().loc[[200,400]],[.0885,.422])
    d = read(EXT+"scn/whole_domain.csv").query("n_each==200 and regime=='common_pps'").set_index("rule")
    close(d.loc["PPS",["named_n","named_disconnected_n","joint_named_accepts_24","localized_4_n"]],
          [888,888,876,0])
    assert d.loc["band","localized_4_n"]==869
    d = read("seq-rpe1/derived/cell-cycle-genes.csv")
    assert d.mapping.value_counts().to_dict()==dict(approved=94,previous=3)
    assert set(d[d.present==0].listed_symbol)=={"FEN1","RRM2","CCNB2"}
    filt = "mapping=='era' and window=='W1' and plane=='expression' and tolerance=='declared'"
    d = read("seq-rpe1/results/replays.csv").query(filt)
    z = d.query("n==50 and pool=='all' and schedule=='planned'")
    assert len(z) == 1
    close(z.iloc[0]["obs_kept_excl_both_rate"], .983)
    live = read("seq-rpe1/results/replays.csv").query(
        "mapping=='era' and pool=='all' and window=='W1' and plane=='live FUCCI' and "
        "tolerance=='declared' and n==50 and schedule=='planned'")
    assert len(live) == 1
    close(live.iloc[0][["middle_frame","gold_rate_deg_h","obs_kept_excl_both_rate"]],[54,-15.974,.8515])


def check_liver():
    sched = read(EXT+"liver/liver-schedules.csv.gz")
    tols = sched[sched.schedule=="0-12-18"].sort_values("fold")["pilot_tolerance_deg"]
    assert len(tols) == 36
    close([tols.min(), tols.median(), tols.max()], [29.14673179, 35.451286565, 48.96906127], 1e-5)
    assert (tols >= 45.0).sum() == 8 and (tols > 22.5).all()
    d = read(EXT+"liver/liver-summary.csv").query("tolerance=='pilot_four_time'")
    for rule, vals in (("PPS", [.53787037, .89384259, .99006944]),
                       ("Normalized window", [.31842593, .68134259, .88712963]),
                       ("Equal spacing", [.31298611, .67365741, .94118056])):
        sub = d[d.rule==rule].sort_values("n_cells")
        close(sub.joint_exclude_distant, vals, 1e-6)
    path = EXT+"cross-study/"
    d = read(path+"library-predictions.csv")
    d = d[(d.population=="Hepatocyte-enriched")&(d.budget==300)]
    assert len(d)==12 and (d.mse_24h < d[["mse_constant","mse_12h"]].min(axis=1)).sum()==11
    for row in d.itertuples():
        assert row.withheld_zt not in map(int,row.training_zt.split())

if __name__ == "__main__":
    check_survey()
    check_design()
    check_drug()
    check_sequencing()
    check_liver()
    print("Sample times, calibration, planning, matched replays and held-out predictions verified.")
